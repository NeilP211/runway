"""Tests for api/routes.py — TestClient-based, synthetic model + DB data.

DB-dependent tests skip gracefully when Postgres is unreachable.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from fitgraph.api.main import create_app
from fitgraph.api.serving import ModelService
from fitgraph.models.hgat import HGAT
from fitgraph.models.type_aware import TypeAwareScorer, TypeSpaceIndex

# ---------------------------------------------------------------------------
# Type-space config (same as in test_serving.py)
# ---------------------------------------------------------------------------

_TYPESPACES_FULL = [
    ("tops", "bottoms"),
    ("tops", "shoes"),
    ("bottoms", "shoes"),
]

# ---------------------------------------------------------------------------
# Helpers — synthetic checkpoint
# ---------------------------------------------------------------------------

_TYPESPACES = [("tops", "bottoms"), ("tops", "shoes"), ("bottoms", "shoes")]
_IN_DIM = 896
_HIDDEN = 256


def _build_checkpoint(base: Path) -> Path:
    vdir = base / "models" / "v1"
    vdir.mkdir(parents=True)

    type_index = TypeSpaceIndex(_TYPESPACES)
    hgat = HGAT(in_dim=_IN_DIM, hidden_dim=_HIDDEN, num_layers=2, num_heads=4, dropout=0.0)
    scorer = TypeAwareScorer(num_spaces=type_index.num_spaces, dim=_HIDDEN)

    torch.save({"hgat": hgat.state_dict(), "scorer": scorer.state_dict()}, vdir / "model.pt")

    type_index_data = type_index.to_dict()
    type_index_data["item_types"] = {"item_001": "tops", "item_002": "bottoms"}
    (vdir / "type_index.json").write_text(json.dumps(type_index_data))
    (vdir / "meta.json").write_text(
        json.dumps(
            {
                "version": "v1",
                "in_dim": _IN_DIM,
                "hidden_dim": _HIDDEN,
                "num_layers": 2,
                "num_heads": 4,
                "dropout": 0.0,
                "num_spaces": type_index.num_spaces,
            }
        )
    )
    return vdir


def _make_image_bytes() -> bytes:
    img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _random_emb() -> list[float]:
    v = np.random.default_rng(42).standard_normal(256).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-12
    return v.tolist()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engine_and_schema():
    """Connect to Postgres and apply schema; skip module if unavailable."""
    try:
        from fitgraph.db.session import apply_schema, get_engine  # noqa: PLC0415

        eng = get_engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        apply_schema(eng)
        return eng
    except (OperationalError, Exception) as exc:
        pytest.skip(f"Postgres unavailable: {exc}")


@pytest.fixture()
def db_session(engine_and_schema):
    """Session that rolls back after each test."""
    from fitgraph.db.session import get_session  # noqa: PLC0415

    factory = get_session(engine_and_schema)
    sess = factory()
    sess.begin_nested()
    yield sess
    sess.rollback()
    sess.close()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    base = tmp_path_factory.mktemp("ckpt")
    return _build_checkpoint(base)


@pytest.fixture()
def loaded_svc(checkpoint: Path) -> ModelService:
    svc = ModelService()
    svc.load(checkpoint)
    return svc


@pytest.fixture()
def client(loaded_svc: ModelService, db_session):
    """TestClient with the model loaded and a live (rolled-back) DB session."""
    from fastapi.testclient import TestClient  # noqa: PLC0415


    app = create_app()

    # Override DB dependency to use the rolled-back session
    from fitgraph.api.routes import _get_db  # noqa: PLC0415

    def _override_db():
        try:
            yield db_session
        except Exception:
            db_session.rollback()
            raise

    # Override model service dependency
    from fitgraph.api.routes import _get_svc  # noqa: PLC0415

    app.dependency_overrides[_get_db] = _override_db
    app.dependency_overrides[_get_svc] = lambda: loaded_svc

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


@pytest.fixture()
def client_no_model(db_session):
    """TestClient with NO model loaded."""
    from fastapi.testclient import TestClient  # noqa: PLC0415

    app = create_app()
    from fitgraph.api.routes import _get_db, _get_svc  # noqa: PLC0415

    def _override_db():
        yield db_session

    app.dependency_overrides[_get_db] = _override_db
    app.dependency_overrides[_get_svc] = lambda: ModelService()  # not loaded

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


# ---------------------------------------------------------------------------
# Helper: seed catalog items into the DB
# ---------------------------------------------------------------------------


def _seed_item(session, item_id: str, title: str, cat: str) -> None:
    session.execute(
        text(
            """
            INSERT INTO items (id, title, description, semantic_category,
                               tags, search_doc, image_path)
            VALUES (
                :id, :title, '', :cat,
                ARRAY[:cat]::text[],
                to_tsvector('english', :title || ' ' || :cat),
                ''
            )
            ON CONFLICT (id) DO NOTHING
            """
        ),
        {"id": item_id, "title": title, "cat": cat},
    )


def _seed_embedding(session, item_id: str, emb: list[float]) -> None:
    from fitgraph.retrieval.pgvector_store import upsert_embeddings  # noqa: PLC0415

    upsert_embeddings(session, [(item_id, emb)], model_version="v1")


def _seed_user(session, email: str) -> int:
    """Insert a user and return its id."""
    from fitgraph.db.models import User  # noqa: PLC0415

    user = User(email=email)
    session.add(user)
    session.flush()
    return user.id


# ---------------------------------------------------------------------------
# Demo user seeding (app startup)
# ---------------------------------------------------------------------------


class TestDemoUser:
    def test_seeding_demo_user_keeps_id_sequence_ahead(self, engine_and_schema):
        """Inserting the demo user with an explicit id=1 must not leave the
        users id sequence behind, or the next new user collides with id=1."""
        from fitgraph.api.main import _ensure_demo_user  # noqa: PLC0415

        _ensure_demo_user()

        with engine_and_schema.connect() as conn:
            max_id = conn.execute(text("SELECT MAX(id) FROM users")).scalar_one()
            last_value, is_called = conn.execute(
                text("SELECT last_value, is_called FROM users_id_seq")
            ).one()
        next_id = last_value + 1 if is_called else last_value
        assert next_id > max_id


# ---------------------------------------------------------------------------
# /healthz
# ---------------------------------------------------------------------------


class TestHealthz:
    def test_healthz_ok(self, client):
        resp = client.get("/healthz")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_version"] == "v1"

    def test_healthz_no_model(self, client_no_model):
        resp = client_no_model.get("/healthz")
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_version"] is None


# ---------------------------------------------------------------------------
# /catalog/search
# ---------------------------------------------------------------------------


class TestCatalogSearch:
    def test_search_returns_matching_items(self, client, db_session):
        # Unique token so the match is isolated from any seeded real catalog.
        _seed_item(db_session, "srch_001", "zqxuniquegarment linen top", "tops")
        _seed_item(db_session, "srch_002", "blue denim jeans", "bottoms")
        db_session.flush()

        resp = client.get("/catalog/search", params={"q": "zqxuniquegarment"})
        assert resp.status_code == 200
        data = resp.json()
        ids = [it["item_id"] for it in data["items"]]
        assert "srch_001" in ids

    def test_search_respects_limit(self, client, db_session):
        for i in range(10):
            _seed_item(db_session, f"lim_{i:03d}", "cotton sweater", "tops")
        db_session.flush()

        resp = client.get("/catalog/search", params={"q": "sweater", "limit": 3})
        assert resp.status_code == 200
        assert len(resp.json()["items"]) <= 3

    def test_search_empty_for_unknown_query(self, client, db_session):
        resp = client.get("/catalog/search", params={"q": "xyzzy_notreal_42"})
        assert resp.status_code == 200
        assert resp.json()["total"] == 0


# ---------------------------------------------------------------------------
# /outfits POST + GET
# ---------------------------------------------------------------------------


class TestOutfits:
    def test_create_outfit(self, client, db_session):
        user_id = _seed_user(db_session, "outfit_create@example.com")
        _seed_item(db_session, "oi_001", "shirt", "tops")
        _seed_item(db_session, "oi_002", "trousers", "bottoms")
        db_session.flush()

        resp = client.post(
            "/outfits",
            json={"user_id": user_id, "name": "Daily Look", "item_ids": ["oi_001", "oi_002"]},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "Daily Look"
        assert data["user_id"] == user_id
        assert set(data["item_ids"]) == {"oi_001", "oi_002"}

    def test_create_outfit_empty_items(self, client, db_session):
        user_id = _seed_user(db_session, "outfit_empty@example.com")
        db_session.flush()

        resp = client.post(
            "/outfits",
            json={"user_id": user_id, "name": "Empty", "item_ids": []},
        )
        assert resp.status_code == 201
        assert resp.json()["item_ids"] == []

    def test_get_outfits_empty(self, client):
        resp = client.get("/outfits", params={"user_id": 999999})
        assert resp.status_code == 200
        assert resp.json()["outfits"] == []

    def test_get_outfits_returns_created_outfit(self, client, db_session):
        user_id = _seed_user(db_session, "outfit_get@example.com")
        _seed_item(db_session, "go_001", "jacket", "tops")
        db_session.flush()

        # Create outfit via POST
        post_resp = client.post(
            "/outfits",
            json={"user_id": user_id, "name": "Weekend", "item_ids": ["go_001"]},
        )
        assert post_resp.status_code == 201

        # GET history
        get_resp = client.get("/outfits", params={"user_id": user_id})
        assert get_resp.status_code == 200
        outfits = get_resp.json()["outfits"]
        assert len(outfits) >= 1
        names = [o["outfit_name"] for o in outfits]
        assert "Weekend" in names


# ---------------------------------------------------------------------------
# DELETE /outfits/{outfit_id}
# ---------------------------------------------------------------------------


class TestDeleteOutfit:
    def _create_outfit(self, client, db_session, email: str, name: str = "Test Look"):
        user_id = _seed_user(db_session, email)
        _seed_item(db_session, f"del_{email[:6]}_001", "shirt", "tops")
        db_session.flush()
        resp = client.post(
            "/outfits",
            json={"user_id": user_id, "name": name, "item_ids": [f"del_{email[:6]}_001"]},
        )
        assert resp.status_code == 201
        return user_id, resp.json()["outfit_id"]

    def test_delete_outfit_returns_200(self, client, db_session):
        user_id, outfit_id = self._create_outfit(
            client, db_session, "del_ok@example.com"
        )
        resp = client.delete(f"/outfits/{outfit_id}", params={"user_id": user_id})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "deleted"
        assert data["outfit_id"] == outfit_id

    def test_delete_outfit_no_longer_in_history(self, client, db_session):
        user_id, outfit_id = self._create_outfit(
            client, db_session, "del_gone@example.com", "Vanishing Look"
        )
        # Confirm it exists first
        get_resp = client.get("/outfits", params={"user_id": user_id})
        assert any(o["outfit_id"] == outfit_id for o in get_resp.json()["outfits"])

        # Delete it
        del_resp = client.delete(f"/outfits/{outfit_id}", params={"user_id": user_id})
        assert del_resp.status_code == 200

        # Should be gone from history
        get_after = client.get("/outfits", params={"user_id": user_id})
        assert get_after.status_code == 200
        assert not any(o["outfit_id"] == outfit_id for o in get_after.json()["outfits"])

    def test_delete_bogus_outfit_404(self, client, db_session):
        user_id = _seed_user(db_session, "del_bogus@example.com")
        db_session.flush()
        resp = client.delete("/outfits/999999999", params={"user_id": user_id})
        assert resp.status_code == 404

    def test_delete_another_users_outfit_404(self, client, db_session):
        # Create two users first, then build the outfit
        user_id_a = _seed_user(db_session, "del_xowner@example.com")
        user_id_b = _seed_user(db_session, "del_xother@example.com")
        _seed_item(db_session, "del_xown_001", "blouse", "tops")
        db_session.flush()

        post_resp = client.post(
            "/outfits",
            json={"user_id": user_id_a, "name": "Owner Look", "item_ids": ["del_xown_001"]},
        )
        assert post_resp.status_code == 201
        outfit_id = post_resp.json()["outfit_id"]

        # user_b tries to delete user_a's outfit — must be 404.
        # Note: the HTTPException causes _override_db to rollback the session
        # savepoint, so we verify the outfit exists via the session directly
        # before the delete attempt.
        from fitgraph.db.models import Outfit as OutfitModel  # noqa: PLC0415

        assert db_session.get(OutfitModel, outfit_id) is not None, (
            "Outfit should exist before cross-user delete attempt"
        )

        resp = client.delete(f"/outfits/{outfit_id}", params={"user_id": user_id_b})
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /feedback
# ---------------------------------------------------------------------------


class TestFeedback:
    def test_feedback_ok(self, client, db_session):
        user_id = _seed_user(db_session, "feedback_ok@example.com")
        db_session.flush()

        resp = client.post(
            "/feedback",
            json={
                "user_id": user_id,
                "query_item_id": "q_001",
                "suggested_item_id": "s_001",
                "rating": 1,
            },
        )
        assert resp.status_code == 200
        # Phase 9: returns "queued" when Redis is up, "ok" when falling back to DB
        assert resp.json()["status"] in {"ok", "queued"}

    def test_feedback_negative_rating(self, client, db_session):
        user_id = _seed_user(db_session, "feedback_neg@example.com")
        db_session.flush()

        resp = client.post(
            "/feedback",
            json={
                "user_id": user_id,
                "query_item_id": "q_002",
                "suggested_item_id": "s_002",
                "rating": -1,
            },
        )
        assert resp.status_code == 200
        # Phase 9: returns "queued" when Redis is up, "ok" when falling back to DB
        assert resp.json()["status"] in {"ok", "queued"}


# ---------------------------------------------------------------------------
# /compatibility
# ---------------------------------------------------------------------------


class TestCompatibility:
    def test_compatibility_returns_score(self, client, db_session):
        emb = _random_emb()
        _seed_item(db_session, "compat_a", "shirt", "tops")
        _seed_item(db_session, "compat_b", "trousers", "bottoms")
        _seed_embedding(db_session, "compat_a", emb)
        _seed_embedding(db_session, "compat_b", emb)
        db_session.flush()

        resp = client.post(
            "/compatibility",
            json={"item_id_a": "compat_a", "item_id_b": "compat_b"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "score" in data
        assert -1.0 <= data["score"] <= 1.0

    def test_compatibility_missing_item_404(self, client):
        resp = client.post(
            "/compatibility",
            json={"item_id_a": "does_not_exist_a", "item_id_b": "does_not_exist_b"},
        )
        assert resp.status_code == 404

    def test_compatibility_no_model_503(self, client_no_model, db_session):
        emb = _random_emb()
        _seed_item(db_session, "compat_nm_a", "shirt", "tops")
        _seed_item(db_session, "compat_nm_b", "trousers", "bottoms")
        _seed_embedding(db_session, "compat_nm_a", emb)
        _seed_embedding(db_session, "compat_nm_b", emb)
        db_session.flush()

        # The client_no_model fixture does NOT override the DB — re-create with db
        app = create_app()
        from fastapi.testclient import TestClient  # noqa: PLC0415

        from fitgraph.api.routes import _get_db, _get_svc  # noqa: PLC0415

        app.dependency_overrides[_get_db] = lambda: (yield db_session)
        app.dependency_overrides[_get_svc] = lambda: ModelService()

        with TestClient(app) as c:
            resp = c.post(
                "/compatibility",
                json={"item_id_a": "compat_nm_a", "item_id_b": "compat_nm_b"},
            )
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# GET /catalog/categories
# ---------------------------------------------------------------------------


class TestCatalogCategories:
    def test_categories_include_seeded_cats(self, client, db_session):
        _seed_item(db_session, "zqxcc_a1", "item a1", "zqxcc_tops")
        _seed_item(db_session, "zqxcc_a2", "item a2", "zqxcc_tops")
        _seed_item(db_session, "zqxcc_b1", "item b1", "zqxcc_shoes")
        db_session.flush()

        resp = client.get("/catalog/categories")
        assert resp.status_code == 200
        data = resp.json()
        assert "categories" in data
        by_cat = {c["category"]: c["count"] for c in data["categories"]}
        assert by_cat["zqxcc_tops"] == 2
        assert by_cat["zqxcc_shoes"] == 1

    def test_categories_ordered_by_count_desc(self, client, db_session):
        for i in range(3):
            _seed_item(db_session, f"zqxcc_ord_big_{i}", f"item {i}", "zqxcc_ord_big")
        _seed_item(db_session, "zqxcc_ord_small_0", "item s", "zqxcc_ord_small")
        db_session.flush()

        resp = client.get("/catalog/categories")
        assert resp.status_code == 200
        cats = [c["category"] for c in resp.json()["categories"]]
        idx_big = cats.index("zqxcc_ord_big")
        idx_small = cats.index("zqxcc_ord_small")
        assert idx_big < idx_small


# ---------------------------------------------------------------------------
# GET /catalog/items
# ---------------------------------------------------------------------------


class TestCatalogItems:
    def test_filters_by_category(self, client, db_session):
        _seed_item(db_session, "zqxci_t1", "top 1", "zqxci_tops")
        _seed_item(db_session, "zqxci_t2", "top 2", "zqxci_tops")
        _seed_item(db_session, "zqxci_s1", "shoe 1", "zqxci_shoes")
        db_session.flush()

        resp = client.get("/catalog/items", params={"category": "zqxci_tops"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["category"] == "zqxci_tops"
        ids = [it["item_id"] for it in data["items"]]
        assert "zqxci_t1" in ids
        assert "zqxci_t2" in ids
        assert "zqxci_s1" not in ids

    def test_paginates(self, client, db_session):
        for i in range(5):
            _seed_item(db_session, f"zqxci_pag_{i}", f"item {i}", "zqxci_pag")
        db_session.flush()

        resp1 = client.get(
            "/catalog/items", params={"category": "zqxci_pag", "limit": 2, "offset": 0}
        )
        resp2 = client.get(
            "/catalog/items", params={"category": "zqxci_pag", "limit": 2, "offset": 2}
        )
        assert resp1.status_code == 200
        assert resp2.status_code == 200
        ids1 = {it["item_id"] for it in resp1.json()["items"]}
        ids2 = {it["item_id"] for it in resp2.json()["items"]}
        assert len(ids1) == 2
        assert len(ids2) == 2
        assert ids1 & ids2 == set()

    def test_empty_for_unknown_category(self, client, db_session):
        resp = client.get("/catalog/items", params={"category": "zqxci_nonexistent_xyz"})
        assert resp.status_code == 200
        assert resp.json()["items"] == []


# ---------------------------------------------------------------------------
# GET /items/{item_id}/outfit-suggestions
# ---------------------------------------------------------------------------


def _build_suggest_checkpoint(base: Path) -> Path:
    """Build a synthetic checkpoint with tops/bottoms/shoes typespaces."""
    vdir = base / "models" / "v1"
    vdir.mkdir(parents=True)

    type_index = TypeSpaceIndex(_TYPESPACES_FULL)
    hgat = HGAT(in_dim=_IN_DIM, hidden_dim=_HIDDEN, num_layers=2, num_heads=4, dropout=0.0)
    scorer = TypeAwareScorer(num_spaces=type_index.num_spaces, dim=_HIDDEN)

    torch.save({"hgat": hgat.state_dict(), "scorer": scorer.state_dict()}, vdir / "model.pt")

    type_index_data = type_index.to_dict()
    type_index_data["item_types"] = {}
    (vdir / "type_index.json").write_text(json.dumps(type_index_data))
    (vdir / "meta.json").write_text(
        json.dumps(
            {
                "version": "v1",
                "in_dim": _IN_DIM,
                "hidden_dim": _HIDDEN,
                "num_layers": 2,
                "num_heads": 4,
                "dropout": 0.0,
                "num_spaces": type_index.num_spaces,
            }
        )
    )
    return vdir


class TestOutfitSuggestions:
    @pytest.fixture()
    def suggest_client(self, tmp_path, db_session):
        """Client with a full synthetic model (tops/bottoms/shoes typespace)."""
        from fastapi.testclient import TestClient  # noqa: PLC0415

        ckpt = _build_suggest_checkpoint(tmp_path)
        svc = ModelService()
        svc.load(ckpt)

        app = create_app()
        from fitgraph.api.routes import _get_db, _get_svc  # noqa: PLC0415

        def _override_db():
            try:
                yield db_session
            except Exception:
                db_session.rollback()
                raise

        app.dependency_overrides[_get_db] = _override_db
        app.dependency_overrides[_get_svc] = lambda: svc

        with TestClient(app, raise_server_exceptions=True) as c:
            yield c

    def test_outfit_suggestions_returns_seed_and_suggestions(self, suggest_client, db_session):
        _seed_item(db_session, "zqxos_seed", "seed top", "zqxos_tops")
        _seed_embedding(db_session, "zqxos_seed", _random_emb())

        for i in range(3):
            _seed_item(db_session, f"zqxos_bot_{i}", f"bottom {i}", "zqxos_bottoms")
            _seed_embedding(db_session, f"zqxos_bot_{i}", _random_emb())
        db_session.flush()

        resp = suggest_client.get(
            "/items/zqxos_seed/outfit-suggestions", params={"per_category": 2}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["seed"]["item_id"] == "zqxos_seed"
        assert "suggestions" in data

    def test_outfit_suggestions_excludes_seed_category(self, suggest_client, db_session):
        _seed_item(db_session, "zqxos_excl_seed", "excl top", "zqxos_excl_tops")
        _seed_embedding(db_session, "zqxos_excl_seed", _random_emb())

        for i in range(2):
            _seed_item(db_session, f"zqxos_excl_bot_{i}", f"bot {i}", "zqxos_excl_bottoms")
            _seed_embedding(db_session, f"zqxos_excl_bot_{i}", _random_emb())
        db_session.flush()

        resp = suggest_client.get(
            "/items/zqxos_excl_seed/outfit-suggestions", params={"per_category": 4}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "zqxos_excl_tops" not in data["suggestions"]

    def test_outfit_suggestions_caps_per_category(self, suggest_client, db_session):
        _seed_item(db_session, "zqxos_cap_seed", "cap top", "zqxos_cap_tops")
        _seed_embedding(db_session, "zqxos_cap_seed", _random_emb())

        for i in range(6):
            _seed_item(db_session, f"zqxos_cap_bot_{i}", f"bot {i}", "zqxos_cap_bottoms")
            _seed_embedding(db_session, f"zqxos_cap_bot_{i}", _random_emb())
        db_session.flush()

        resp = suggest_client.get(
            "/items/zqxos_cap_seed/outfit-suggestions", params={"per_category": 2}
        )
        assert resp.status_code == 200
        data = resp.json()
        for cat_items in data["suggestions"].values():
            assert len(cat_items) <= 2

    def test_outfit_suggestions_404_for_bogus_seed(self, suggest_client, db_session):
        resp = suggest_client.get("/items/zqxos_bogus_nonexistent_xyz/outfit-suggestions")
        assert resp.status_code == 404

    def test_outfit_suggestions_503_no_model(self, db_session):
        from fastapi.testclient import TestClient  # noqa: PLC0415

        app = create_app()
        from fitgraph.api.routes import _get_db, _get_svc  # noqa: PLC0415

        def _override_db():
            yield db_session

        app.dependency_overrides[_get_db] = _override_db
        app.dependency_overrides[_get_svc] = lambda: ModelService()

        with TestClient(app) as c:
            resp = c.get("/items/some_item/outfit-suggestions")
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# GET /images/{item_id}
# ---------------------------------------------------------------------------


class TestImages:
    """Tests for the /images/{item_id} endpoint."""

    def _make_client(self):
        """Return a TestClient without any DB/model overrides (not needed for images)."""
        from fastapi.testclient import TestClient  # noqa: PLC0415

        from fitgraph.api.main import create_app  # noqa: PLC0415

        app = create_app()
        return TestClient(app, raise_server_exceptions=True)

    def test_image_not_found_returns_404(self):
        """A bogus item_id should return 404."""
        client = self._make_client()
        resp = client.get("/images/this_item_does_not_exist_xyzzy")
        assert resp.status_code == 404

    def test_image_exists_returns_200(self, tmp_path):
        """When the images directory contains a JPEG, the endpoint returns it."""
        import fitgraph.api.routes as routes_module  # noqa: PLC0415

        # Build a fake images dir with one image
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        fake_item_id = "test_img_001"
        img_bytes = _make_image_bytes()
        (images_dir / f"{fake_item_id}.jpg").write_bytes(img_bytes)

        original_dir = routes_module._IMAGES_DIR
        try:
            routes_module._IMAGES_DIR = images_dir
            client = self._make_client()
            resp = client.get(f"/images/{fake_item_id}")
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("image/jpeg")
        finally:
            routes_module._IMAGES_DIR = original_dir

    def test_image_exists_on_disk_returns_200(self):
        """If the real dataset images dir exists, fetch the first image found."""
        from pathlib import Path  # noqa: PLC0415

        real_images_dir = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "raw"
            / "polyvore-outfit-dataset"
            / "polyvore_outfits"
            / "images"
        )
        if not real_images_dir.is_dir():
            pytest.skip("Real dataset images directory not present")

        # Pick the first JPEG in the directory
        jpegs = sorted(real_images_dir.glob("*.jpg"))
        if not jpegs:
            pytest.skip("No JPEG images found in dataset images dir")

        item_id = jpegs[0].stem
        client = self._make_client()
        resp = client.get(f"/images/{item_id}")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("image/jpeg")


# ---------------------------------------------------------------------------
# DB session dependency: one engine (and pool) shared across requests
# ---------------------------------------------------------------------------


def test_get_db_reuses_one_engine_across_requests(monkeypatch):
    """Each request must not build a new engine, or every request leaks a pool."""
    from sqlalchemy import create_engine  # noqa: PLC0415

    import fitgraph.api.routes as routes_module  # noqa: PLC0415

    created = []

    def _fake_get_engine():
        eng = create_engine("sqlite://")
        created.append(eng)
        return eng

    monkeypatch.setattr(routes_module, "get_engine", _fake_get_engine)
    routes_module._session_factory.cache_clear()
    try:
        for _ in range(3):
            gen = routes_module._get_db()
            next(gen)
            gen.close()
        assert len(created) == 1
    finally:
        routes_module._session_factory.cache_clear()
