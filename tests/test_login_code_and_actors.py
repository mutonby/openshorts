"""Google sign-in code exchange helpers, and private SaaSShorts actors.

The Google callback used to put the 30-day session JWT in the redirect's URL
hash. It now hands a single-use code bound to a challenge the dashboard made
in the same tab; the database round trip is exercised against production
after deploy, the rules a request can trip over are pinned here.

Generated actor images used to land in the shared, publicly listed gallery
with the product they were holding in the caption. They now go to a private
prefix per user and come back as presigned URLs.
"""
import base64
import hashlib
import io
import json
import secrets
from datetime import datetime, timezone

import pytest


class TestLoginCodeHelpers:
    @pytest.fixture(autouse=True)
    def _auth(self):
        pytest.importorskip("jwt")
        from cloud import auth
        self.auth = auth

    def test_challenge_is_base64url_sha256_of_the_verifier(self):
        verifier = secrets.token_urlsafe(32)
        expected = base64.urlsafe_b64encode(
            hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        assert self.auth.challenge_for(verifier) == expected
        assert self.auth.valid_challenge(expected)

    def test_challenge_shape_is_checked(self):
        for bad in (None, "", "short", "x" * 44, "a" * 42 + "=", "a" * 42 + "/"):
            assert not self.auth.valid_challenge(bad), bad

    def test_exchange_rejects_malformed_input_before_the_database(self):
        from fastapi import HTTPException
        import asyncio
        for code, verifier in (("", "v" * 43), ("c" * 201, "v" * 43), ("abc", "short")):
            with pytest.raises(HTTPException) as exc:
                asyncio.run(self.auth.exchange_login_code(
                    self.auth.LoginExchangeRequest(code=code, verifier=verifier)))
            assert exc.value.status_code == 400


class TestLoginCodeTable:
    def test_is_erased_with_the_account(self):
        from cloud import account
        from cloud.models import LoginCode
        assert LoginCode in account.USER_OWNED_TABLES


class _FakeS3:
    def __init__(self, objects=None):
        self.objects = dict(objects or {})
        self.presigned = []
        self.gets = 0
        self.lists = 0

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        self.objects[key] = open(path, "rb").read()

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[Key] = Body

    def generate_presigned_url(self, op, Params, ExpiresIn):
        self.presigned.append(Params["Key"])
        return f"https://signed.example/{Params['Key']}?X-Amz-Expires={ExpiresIn}"

    def get_paginator(self, name):
        fake = self

        class _P:
            def paginate(self, Bucket, Prefix):
                fake.lists += 1
                when = datetime(2026, 10, 1, tzinfo=timezone.utc)
                yield {"Contents": [{"Key": k, "LastModified": when}
                                    for k in sorted(fake.objects) if k.startswith(Prefix)]}
        return _P()

    def get_object(self, Bucket, Key):
        self.gets += 1
        return {"Body": io.BytesIO(self.objects[Key])}


class TestActorStorage:
    @pytest.fixture()
    def s3(self, monkeypatch):
        s3_uploader = pytest.importorskip("s3_uploader")
        fake = _FakeS3({
            "avatars/actor_1_ab12cd34.png": b"png",
            "avatars/actor_1_ab12cd34.json":
                b'{"description": "young woman smiling (holding Acme invoicing app)"}',
        })
        monkeypatch.setattr(s3_uploader, "get_s3_client", lambda: fake)
        monkeypatch.setenv("AWS_S3_PUBLIC_BUCKET", "bucket")
        for name in s3_uploader._R2_ENV:
            monkeypatch.delenv(name, raising=False)
        s3_uploader._invalidate_actor_gallery_cache()
        s3_uploader._video_gallery_cache["data"] = None
        yield s3_uploader, fake
        s3_uploader._invalidate_actor_gallery_cache()
        s3_uploader._video_gallery_cache["data"] = None

    def test_owned_actor_goes_private_and_comes_back_presigned(self, s3, tmp_path):
        mod, fake = s3
        img = tmp_path / "actor_1.png"
        img.write_bytes(b"x" * 2000)
        url = mod.upload_actor_to_s3(str(img), description="man (holding Acme)", owner_tag="tag123")
        keys = [k for k in fake.objects if k.startswith(mod.PRIVATE_ACTOR_PREFIX)]
        assert {k.rsplit(".", 1)[1] for k in keys} == {"png", "json"}
        assert all(k.startswith(f"{mod.PRIVATE_ACTOR_PREFIX}tag123/") for k in keys)
        assert url.startswith("https://signed.example/private/actors/tag123/")
        assert not any(k.startswith("avatars/actor_1_") and k.endswith(".png") and k != "avatars/actor_1_ab12cd34.png"
                       for k in fake.objects)

    def test_self_host_actor_still_goes_to_the_shared_gallery(self, s3, tmp_path):
        mod, fake = s3
        img = tmp_path / "actor_2.png"
        img.write_bytes(b"x" * 2000)
        url = mod.upload_actor_to_s3(str(img), description="d")
        assert "/avatars/actor_2_" in url

    def test_gallery_strips_the_product_from_shared_captions(self, s3):
        mod, _ = s3
        images = mod.list_actor_gallery()
        assert [i["description"] for i in images] == ["young woman smiling"]

    def test_gallery_shows_the_callers_own_actors_first_and_only_theirs(self, s3, tmp_path):
        mod, fake = s3
        img = tmp_path / "actor_3.png"
        img.write_bytes(b"x" * 2000)
        mod.upload_actor_to_s3(str(img), description="mine (holding Acme)", owner_tag="me")
        mod.upload_actor_to_s3(str(img), description="theirs (holding Other)", owner_tag="them")
        anon = mod.list_actor_gallery()
        assert all("private/" not in i["url"] for i in anon)
        mine = mod.list_actor_gallery("me")
        assert mine[0]["mine"] and mine[0]["description"] == "mine (holding Acme)"
        assert mine[0]["url"].startswith("https://signed.example/private/actors/me/")
        assert not any("/them/" in i["url"] for i in mine)

    def test_captions_are_read_in_parallel_and_stay_with_their_actor(self, s3, monkeypatch):
        import threading
        mod, fake = s3
        for i in range(7):
            fake.put_object(Bucket="b", Key=f"avatars/p{i}.png", Body=b"img")
            fake.put_object(Bucket="b", Key=f"avatars/p{i}.json",
                            Body=json.dumps({"description": f"person {i}"}).encode())
        fake.put_object(Bucket="b", Key="avatars/nocaption.png", Body=b"img")
        # 8 captions (one comes with the fixture), each waiting for three others: one after
        # another this would time out.
        together = threading.Barrier(4, timeout=5)
        real = mod._read_description

        def read(store, key):
            together.wait()
            return real(store, key)

        monkeypatch.setattr(mod, "_read_description", read)
        captions = {i["key"]: i["description"] for i in mod.list_actor_gallery()}
        assert {f"avatars/p{i}.png": f"person {i}" for i in range(7)}.items() <= captions.items()
        assert captions["avatars/nocaption.png"] == ""

    def test_shared_gallery_is_read_from_s3_once_per_ttl(self, s3, monkeypatch):
        mod, fake = s3
        clock = [1000.0]
        monkeypatch.setattr(mod.time_module, "time", lambda: clock[0])
        first = mod.list_actor_gallery()
        gets, lists = fake.gets, fake.lists
        assert (gets, lists) == (1, 1)
        for _ in range(5):
            assert mod.list_actor_gallery() == first
        assert (fake.gets, fake.lists) == (gets, lists)
        clock[0] += mod.CACHE_TTL_SECONDS + 1
        mod.list_actor_gallery()
        assert (fake.gets, fake.lists) == (gets + 1, lists + 1)

    def test_new_shared_actor_shows_up_at_once(self, s3, tmp_path):
        mod, _ = s3
        assert len(mod.list_actor_gallery()) == 1
        img = tmp_path / "actor_4.png"
        img.write_bytes(b"x" * 2000)
        mod.upload_actor_to_s3(str(img), description="new face")
        assert len(mod.list_actor_gallery()) == 2

    def test_own_actors_are_never_served_from_the_cache(self, s3, tmp_path):
        mod, _ = s3
        assert not any(i.get("mine") for i in mod.list_actor_gallery("me"))
        img = tmp_path / "actor_5.png"
        img.write_bytes(b"x" * 2000)
        mod.upload_actor_to_s3(str(img), description="mine", owner_tag="me")
        mine = mod.list_actor_gallery("me")
        assert mine[0]["mine"] and mine[0]["description"] == "mine"
        assert not any(i.get("mine") for i in mod.list_actor_gallery("them"))

    def test_callers_cannot_change_the_cached_gallery(self, s3):
        mod, _ = s3
        mod.list_actor_gallery()[0]["description"] = "edited"
        assert mod.list_actor_gallery()[0]["description"] == "young woman smiling"

    def test_a_failed_listing_is_not_cached(self, s3, monkeypatch):
        mod, fake = s3
        real = fake.get_paginator

        def broken(name):
            raise RuntimeError("s3 down")
        monkeypatch.setattr(fake, "get_paginator", broken)
        assert mod.list_actor_gallery() == []
        monkeypatch.setattr(fake, "get_paginator", real)
        assert len(mod.list_actor_gallery()) == 1


class TestGalleryOnR2:
    """With the R2 media bucket and its custom domain configured, the galleries
    live in R2 under gallery/ and are served from that domain."""

    BASE = "https://cdn.example.test"

    @pytest.fixture()
    def r2(self, monkeypatch):
        s3_uploader = pytest.importorskip("s3_uploader")
        old = "https://old-bucket.s3.eu-west-3.amazonaws.com"
        fake = _FakeS3({
            "gallery/avatars/actor_1_ab12cd34.png": b"png",
            "gallery/avatars/actor_1_ab12cd34.json":
                b'{"description": "young woman smiling (holding Acme invoicing app)"}',
            "gallery/videos/abc12345/video.mp4": b"mp4",
            "gallery/videos/abc12345/actor.png": b"png",
            "gallery/videos/abc12345/metadata.json": json.dumps({
                "video_id": "abc12345",
                "video_url": f"{old}/videos/abc12345/video.mp4",
                "actor_url": f"{old}/videos/abc12345/actor.png",
            }).encode(),
            "users/u1/job/clip.mp4": b"not gallery",
        })
        s3_called = []
        monkeypatch.setattr(s3_uploader, "get_s3_client", lambda: s3_called.append(1))
        monkeypatch.setattr(s3_uploader, "_r2_client", lambda env: fake)
        for name, value in (("R2_ENDPOINT", "https://r2.example.test"), ("R2_BUCKET", "media"),
                            ("R2_ACCESS_KEY_ID", "k"), ("R2_SECRET_ACCESS_KEY", "s"),
                            ("R2_PUBLIC_BASE", self.BASE + "/")):
            monkeypatch.setenv(name, value)
        s3_uploader._invalidate_actor_gallery_cache()
        s3_uploader._video_gallery_cache["data"] = None
        yield s3_uploader, fake, s3_called
        s3_uploader._invalidate_actor_gallery_cache()
        s3_uploader._video_gallery_cache["data"] = None

    def test_shared_actors_are_served_from_the_custom_domain(self, r2):
        mod, _, s3_called = r2
        images = mod.list_actor_gallery()
        assert [i["url"] for i in images] == [f"{self.BASE}/gallery/avatars/actor_1_ab12cd34.png"]
        assert images[0]["key"] == "avatars/actor_1_ab12cd34.png"
        assert images[0]["description"] == "young woman smiling"
        assert not s3_called

    def test_uploads_land_under_the_gallery_prefix(self, r2, tmp_path):
        mod, fake, _ = r2
        img = tmp_path / "actor_9.png"
        img.write_bytes(b"x" * 2000)
        url = mod.upload_actor_to_s3(str(img), description="new face")
        key = url[len(self.BASE) + 1:]
        assert key.startswith("gallery/avatars/actor_9_") and key in fake.objects
        assert key.rsplit(".", 1)[0] + ".json" in fake.objects
        assert len(mod.list_actor_gallery()) == 2

    def test_own_actor_gets_a_custom_domain_link_not_a_signed_s3_one(self, r2, tmp_path):
        mod, fake, _ = r2
        img = tmp_path / "actor_8.png"
        img.write_bytes(b"x" * 2000)
        url = mod.upload_actor_to_s3(str(img), description="mine (holding Acme)", owner_tag="me")
        assert url.startswith(f"{self.BASE}/gallery/private/actors/me/")
        assert not fake.presigned
        mine = mod.list_actor_gallery("me")
        assert mine[0]["mine"] and mine[0]["url"] == url
        assert not any(i.get("mine") for i in mod.list_actor_gallery("them"))

    def test_video_gallery_links_point_at_where_the_files_are_now(self, r2):
        mod, _, _ = r2
        videos = mod.list_video_gallery()
        assert len(videos) == 1
        assert videos[0]["video_url"] == f"{self.BASE}/gallery/videos/abc12345/video.mp4"
        assert videos[0]["actor_url"] == f"{self.BASE}/gallery/videos/abc12345/actor.png"

    def test_new_gallery_video_goes_to_r2(self, r2, tmp_path):
        mod, fake, _ = r2
        video = tmp_path / "v.mp4"
        video.write_bytes(b"v" * 10)
        actor = tmp_path / "a.png"
        actor.write_bytes(b"a" * 10)
        res = mod.upload_video_to_gallery(str(video), str(actor), {"title": "t"}, video_id="new00001")
        assert res["video_url"] == f"{self.BASE}/gallery/videos/new00001/video.mp4"
        assert {"gallery/videos/new00001/video.mp4", "gallery/videos/new00001/actor.png",
                "gallery/videos/new00001/metadata.json"} <= set(fake.objects)
        assert len(mod.list_video_gallery()) == 2

    def test_half_configured_r2_keeps_the_s3_bucket(self, r2, monkeypatch):
        mod, _, s3_called = r2
        monkeypatch.delenv("R2_PUBLIC_BASE")
        mod.list_actor_gallery()
        assert s3_called
