import os
from dotenv import load_dotenv
load_dotenv()
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.exceptions import ClientError
import logging

# Configure silent logging for boto3 and botocore
logging.getLogger('boto3').setLevel(logging.CRITICAL)
logging.getLogger('botocore').setLevel(logging.CRITICAL)
logging.getLogger('s3transfer').setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def upload_file_to_s3(file_path, bucket_name, s3_key):
    """
    Upload a file to an S3 bucket silently.
    """
    access_key = os.environ.get('AWS_ACCESS_KEY_ID')
    secret_key = os.environ.get('AWS_SECRET_ACCESS_KEY')
    region = os.environ.get('AWS_REGION', 'eu-west-3')

    if not access_key or not secret_key:
        return False

    s3_client = boto3.client(
        's3',
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region
    )
    try:
        # Extra arguments for public read if needed, but the user didn't specify.
        # Given the bucket name, it might be for a web app.
        s3_client.upload_file(file_path, bucket_name, s3_key)
        return True
    except ClientError:
        return False
    except Exception:
        return False


from botocore.config import Config
import json
from urllib.parse import quote
import time as time_module

# Simple in-memory cache for gallery clips
_clips_cache = {
    "data": None,
    "timestamp": 0
}
CACHE_TTL_SECONDS = 300  # 5 minutes
# Parallel reads of actor captions; boto3 keeps 10 connections per client by default.
DESCRIPTION_READERS = 10

def get_s3_client():
    """Returns an authenticated S3 client."""
    access_key = os.environ.get('AWS_ACCESS_KEY_ID')
    secret_key = os.environ.get('AWS_SECRET_ACCESS_KEY')
    region = os.environ.get('AWS_REGION', 'eu-west-3')

    if not access_key or not secret_key:
        return None

    return boto3.client(
        's3',
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
        config=Config(signature_version='s3v4')
    )

def generate_presigned_url(bucket_name, object_key, expiration=3600):
    """Generate a presigned URL to share an S3 object."""
    s3_client = get_s3_client()
    if not s3_client:
        return None
    try:
        response = s3_client.generate_presigned_url('get_object',
                                                    Params={'Bucket': bucket_name,
                                                            'Key': object_key},
                                                    ExpiresIn=expiration)
        return response
    except ClientError as e:
        logger.error(e)
        return None

def list_all_clips(bucket_name=None, limit=50, force_refresh=False):
    """
    List recent clips from the S3 bucket by finding metadata files.
    Returns a list of dicts containing clip info and signed URLs.
    
    Args:
        bucket_name: S3 bucket name (defaults to AWS_S3_BUCKET env var)
        limit: Maximum number of clips to return (default 50 for speed)
        force_refresh: If True, bypass cache
    """
    global _clips_cache
    
    # Check cache first
    now = time_module.time()
    if not force_refresh and _clips_cache["data"] is not None:
        if now - _clips_cache["timestamp"] < CACHE_TTL_SECONDS:
            cached = _clips_cache["data"]
            return cached[:limit] if limit else cached
    
    if not bucket_name:
        bucket_name = os.environ.get('AWS_S3_BUCKET', 'my-clips-bucket')

    s3_client = get_s3_client()
    if not s3_client:
        return []

    all_clips = []
    
    try:
        # List all objects in bucket
        # Note: For very large buckets, pagination is needed. 
        # Assuming reasonable size for now, but adding continuation token support is best practice.
        paginator = s3_client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=bucket_name)

        metadata_files = []
        for page in pages:
            if 'Contents' in page:
                for obj in page['Contents']:
                    if obj['Key'].endswith('_metadata.json'):
                         metadata_files.append(obj)
        
        # Sort metadata by LastModified (newest first)
        metadata_files.sort(key=lambda x: x['LastModified'], reverse=True)

        for meta_obj in metadata_files:
            key = meta_obj['Key']
            # key format: {job_id}/..._metadata.json
            
            # Read metadata content
            try:
                obj_resp = s3_client.get_object(Bucket=bucket_name, Key=key)
                content = obj_resp['Body'].read().decode('utf-8')
                data = json.loads(content)
                
                parts = key.split('/')
                job_id = parts[0] if len(parts) > 1 else "unknown"
                # Filename base for clips in same folder
                # Meta key: "job_id/filename_metadata.json"
                # Base name in metadata usually matches filename without ext
                meta_filename = os.path.basename(key) 
                base_name = meta_filename.replace('_metadata.json', '')
                
                clips_data = data.get('shorts', [])
                
                for i, clip in enumerate(clips_data):
                    clip_filename = f"{base_name}_clip_{i+1}.mp4"
                    clip_key = f"{job_id}/{clip_filename}"
                    
                    # Generate signed URL
                    signed_url = generate_presigned_url(bucket_name, clip_key, expiration=7200) # 2 hours
                    
                    if signed_url:
                        all_clips.append({
                            "job_id": job_id,
                            "index": i,
                            "url": signed_url,
                            "title": clip.get('video_title_for_youtube_short', 'Untitled Clip'),
                            "tiktok_desc": clip.get('video_description_for_tiktok', ''),
                            "insta_desc": clip.get('video_description_for_instagram', ''),
                            "created_at": meta_obj['LastModified'].isoformat(),
                            "duration": clip.get('end', 0) - clip.get('start', 0)
                        })
                        
                        # Early exit if we have enough clips
                        if limit and len(all_clips) >= limit:
                            break
                
                # Early exit if we have enough clips
                if limit and len(all_clips) >= limit:
                    break

            except Exception as e:
                logger.error(f"Error processing metadata {key}: {e}")
                continue

    except Exception as e:
        logger.error(f"Error listing bucket: {e}")
        return []
    
    # Update cache with full results (keep for pagination later)
    _clips_cache["data"] = all_clips
    _clips_cache["timestamp"] = now

    return all_clips[:limit] if limit else all_clips

# ── Public gallery store ────────────────────────────────────────────
# The shared actor gallery, the users' own actors and the UGC video gallery
# live in one public store. With the R2 media bucket configured and served
# from its custom domain (R2_PUBLIC_BASE) that store is R2, under
# GALLERY_PREFIX: R2 charges nothing for egress, and these files are read
# straight by browsers on every gallery view. Without it (self-host) it is the
# S3 bucket AWS_S3_PUBLIC_BUCKET at its root, as before.
GALLERY_PREFIX = "gallery/"

_R2_ENV = ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID",
           "R2_SECRET_ACCESS_KEY", "R2_PUBLIC_BASE")
_r2_clients = {}


class _GalleryStore:
    """Where gallery objects live. ``rel`` keys are the layout below the
    store's prefix (``avatars/...``, ``videos/<id>/...``, ``private/actors/...``),
    the same on S3 and R2."""

    def __init__(self, client, bucket, prefix, public_base, presign_private):
        self.client = client
        self.bucket = bucket
        self.prefix = prefix
        self.public_base = public_base.rstrip("/")
        # S3 hands a user's own actors out as presigned links. On R2 the
        # signed S3 endpoint is not one browsers can fetch reliably (see
        # cloud.config r2_public_base), so they go out on the custom domain
        # and their random key is the capability, like the clip library.
        self.presign_private = presign_private

    def key(self, rel):
        return f"{self.prefix}{rel}"

    def rel(self, key):
        return key[len(self.prefix):] if self.prefix and key.startswith(self.prefix) else key

    def public_url(self, rel):
        return f"{self.public_base}/{quote(self.key(rel), safe='/')}"


def _r2_client(env):
    cache_key = (env["R2_ENDPOINT"], env["R2_ACCESS_KEY_ID"])
    client = _r2_clients.get(cache_key)
    if client is None:
        client = boto3.client(
            "s3",
            endpoint_url=env["R2_ENDPOINT"],
            aws_access_key_id=env["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
            config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
        )
        _r2_clients[cache_key] = client
    return client


def _gallery_store():
    """The public gallery store, or None when no storage is configured."""
    env = {name: os.environ.get(name, "").strip() for name in _R2_ENV}
    if all(env.values()):
        return _GalleryStore(_r2_client(env), env["R2_BUCKET"], GALLERY_PREFIX,
                             env["R2_PUBLIC_BASE"], presign_private=False)
    s3_client = get_s3_client()
    if not s3_client:
        return None
    bucket_name = os.environ.get('AWS_S3_PUBLIC_BUCKET', 'my-public-bucket')
    region = os.environ.get('AWS_REGION', 'eu-west-3')
    return _GalleryStore(s3_client, bucket_name, "",
                         f"https://{bucket_name}.s3.{region}.amazonaws.com",
                         presign_private=True)


# Actors generated for a signed-in user are theirs: the prompt that made them
# names the product they are holding. They live under a prefix the public
# gallery never lists, with a random key (presigned on S3, where SigV4 caps
# links at 7 days). The shared ``avatars/`` gallery keeps the images that were
# published there before, minus the product half of their description.
PRIVATE_ACTOR_PREFIX = "private/actors/"
ACTOR_URL_TTL_SECONDS = int(os.environ.get("ACTOR_URL_TTL_SECONDS", str(7 * 24 * 3600)))

import re as _re
_HOLDING_RE = _re.compile(r"\s*\(holding .*\)\s*$", _re.DOTALL)


def public_actor_description(description):
    """The gallery caption without the "(holding <product>)" part."""
    return _HOLDING_RE.sub("", description or "").strip()


def _presign(s3_client, bucket_name, key, ttl=None):
    return s3_client.generate_presigned_url(
        'get_object', Params={'Bucket': bucket_name, 'Key': key},
        ExpiresIn=int(ttl or ACTOR_URL_TTL_SECONDS))


def _private_actor_url(store, rel):
    if store.presign_private:
        return _presign(store.client, store.bucket, store.key(rel))
    return store.public_url(rel)


def upload_actor_to_s3(file_path, description="", owner_tag=None):
    """
    Upload an actor image. With ``owner_tag`` (cloud: an opaque per-user tag)
    it goes to the owner's private prefix; without one (self-host) to the
    public gallery, as before.
    Returns the URL or None on failure.
    """
    store = _gallery_store()
    if not store:
        return None

    import uuid
    filename = os.path.basename(file_path)
    name, ext = os.path.splitext(filename)
    if owner_tag:
        rel = f"{PRIVATE_ACTOR_PREFIX}{owner_tag}/{uuid.uuid4().hex}{ext}"
    else:
        rel = f"avatars/{name}_{str(uuid.uuid4())[:8]}{ext}"

    try:
        # Skip broken/tiny files
        if os.path.getsize(file_path) < 1000:
            logger.warning(f"Skipping tiny file ({os.path.getsize(file_path)} bytes): {file_path}")
            return None

        store.client.upload_file(
            file_path, store.bucket, store.key(rel),
            ExtraArgs={'ContentType': 'image/png'},
        )
        url = _private_actor_url(store, rel) if owner_tag else store.public_url(rel)

        # Save metadata JSON alongside the image
        if description:
            import datetime
            meta = {
                "description": description,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
            }
            if not owner_tag:
                meta["url"] = url
            store.client.put_object(
                Bucket=store.bucket, Key=store.key(rel.rsplit('.', 1)[0] + '.json'),
                Body=json.dumps(meta, ensure_ascii=False).encode('utf-8'),
                ContentType='application/json',
            )

        if not owner_tag:
            _invalidate_actor_gallery_cache()
        logger.info(f"Uploaded actor to gallery: {rel}")
        return url
    except Exception as e:
        logger.error(f"Failed to upload actor to gallery: {e}")
        return None


def _list_actor_prefix(store, rel_prefix):
    """{base_rel: {'image': obj, 'meta_key': key}} under one prefix."""
    paginator = store.client.get_paginator('list_objects_v2')
    all_objects = {}
    for page in paginator.paginate(Bucket=store.bucket, Prefix=store.key(rel_prefix)):
        for obj in page.get('Contents', []):
            key = obj['Key']
            base = store.rel(key).rsplit('.', 1)[0]
            entry = all_objects.setdefault(base, {})
            if key.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                entry['image'] = obj
            elif key.endswith('.json'):
                entry['meta_key'] = key
    return all_objects


def _read_description(store, meta_key):
    try:
        meta_resp = store.client.get_object(Bucket=store.bucket, Key=meta_key)
        return json.loads(meta_resp['Body'].read().decode('utf-8')).get('description', '')
    except Exception:
        return ''


def _read_descriptions(store, found):
    """{base: caption} of the actors in ``found``, read in parallel: one small GET each, and
    one after another the gallery took ~6 s to open whenever its cache had expired."""
    keys = {base: data['meta_key'] for base, data in found.items()
            if 'image' in data and 'meta_key' in data}
    if not keys:
        return {}
    with ThreadPoolExecutor(max_workers=min(DESCRIPTION_READERS, len(keys))) as pool:
        return dict(zip(keys, pool.map(lambda key: _read_description(store, key), keys.values())))


def list_actor_gallery(owner_tag=None):
    """
    The shared actor gallery (public images, product stripped from their
    captions) plus, with ``owner_tag``, the caller's own private actors (full
    caption: it is their own prompt). Newest first, the caller's own ahead of
    the shared ones.
    """
    store = _gallery_store()
    if not store:
        return []

    try:
        own = []
        if owner_tag:
            found = _list_actor_prefix(store, f"{PRIVATE_ACTOR_PREFIX}{owner_tag}/")
            captions = _read_descriptions(store, found)
            for base, data in found.items():
                if 'image' not in data:
                    continue
                obj = data['image']
                own.append({
                    "url": _private_actor_url(store, store.rel(obj['Key'])),
                    "key": obj['Key'].rsplit('/', 1)[-1],
                    "created_at": obj['LastModified'].isoformat(),
                    "description": captions.get(base, ""),
                    "mine": True,
                })
        own.sort(key=lambda x: x['created_at'], reverse=True)
        shared = _shared_actor_gallery(store)
        return own + [dict(item) for item in shared]

    except Exception as e:
        logger.error(f"Failed to list actor gallery: {e}")
        return []


# The shared gallery is the same for every caller, and building it costs one
# LIST plus one GET per actor (its caption), so rebuilding it on every page
# view does not scale with traffic. It is kept for CACHE_TTL_SECONDS and
# dropped when a new shared actor is uploaded.
# The caller's own private actors are not cached: they are per user and few.
_actor_gallery_cache = {
    "data": None,
    "timestamp": 0,
    "store": None,
}


def _invalidate_actor_gallery_cache():
    _actor_gallery_cache["data"] = None
    _actor_gallery_cache["timestamp"] = 0


def _shared_actor_gallery(store):
    now = time_module.time()
    cached = _actor_gallery_cache["data"]
    where = (store.bucket, store.prefix, store.public_base)
    if (cached is not None and _actor_gallery_cache["store"] == where
            and now - _actor_gallery_cache["timestamp"] < CACHE_TTL_SECONDS):
        return cached

    shared = []
    found = _list_actor_prefix(store, 'avatars/')
    captions = _read_descriptions(store, found)
    for base, data in found.items():
        if 'image' not in data:
            continue
        obj = data['image']
        rel = store.rel(obj['Key'])
        shared.append({
            "url": store.public_url(rel),
            "key": rel,
            "created_at": obj['LastModified'].isoformat(),
            "description": public_actor_description(captions[base]) if base in captions else "",
        })
    shared.sort(key=lambda x: x['created_at'], reverse=True)

    _actor_gallery_cache["data"] = shared
    _actor_gallery_cache["timestamp"] = now
    _actor_gallery_cache["store"] = where
    return shared


# ── SaaS Video Gallery (public store) ───────────────────────────────

_video_gallery_cache = {
    "data": None,
    "timestamp": 0,
}

def upload_video_to_gallery(video_path, actor_image_path, metadata, video_id=None):
    """
    Upload a generated UGC video + actor + metadata to the public gallery store.
    Returns dict with public URLs or None on failure.
    """
    import uuid
    store = _gallery_store()
    if not store:
        return None

    if not video_id:
        video_id = str(uuid.uuid4())[:8]

    results = {}

    try:
        # Upload video
        if os.path.exists(video_path):
            rel = f"videos/{video_id}/video.mp4"
            store.client.upload_file(video_path, store.bucket, store.key(rel),
                                     ExtraArgs={'ContentType': 'video/mp4'})
            results["video_url"] = store.public_url(rel)

        # Upload actor image
        if actor_image_path and os.path.exists(actor_image_path):
            rel = f"videos/{video_id}/actor.png"
            store.client.upload_file(actor_image_path, store.bucket, store.key(rel),
                                     ExtraArgs={'ContentType': 'image/png'})
            results["actor_url"] = store.public_url(rel)

        # Build and upload metadata
        import datetime
        metadata["video_id"] = video_id
        metadata["video_url"] = results.get("video_url", "")
        metadata["actor_url"] = results.get("actor_url", "")
        metadata["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")

        meta_json = json.dumps(metadata, ensure_ascii=False, indent=2)
        rel = f"videos/{video_id}/metadata.json"
        store.client.put_object(
            Bucket=store.bucket, Key=store.key(rel),
            Body=meta_json.encode('utf-8'),
            ContentType='application/json',
        )
        results["metadata_url"] = store.public_url(rel)
        results["video_id"] = video_id

        logger.info(f"Uploaded video gallery: {video_id}")

        # Invalidate cache
        _video_gallery_cache["data"] = None

        return results

    except Exception as e:
        logger.error(f"Failed to upload video to gallery: {e}")
        return None


def list_video_gallery(limit=50, force_refresh=False):
    """
    List all UGC videos from the public gallery store.
    Returns list of metadata dicts, newest first. The media URLs come from the
    objects actually in the store, not from the ones written into the
    metadata, so moving the store does not leave stale links behind.
    """
    global _video_gallery_cache

    now = time_module.time()
    if not force_refresh and _video_gallery_cache["data"] is not None:
        if now - _video_gallery_cache["timestamp"] < CACHE_TTL_SECONDS:
            cached = _video_gallery_cache["data"]
            return cached[:limit] if limit else cached

    store = _gallery_store()
    if not store:
        return []

    videos = []

    try:
        paginator = store.client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=store.bucket, Prefix=store.key('videos/'))

        meta_files = []
        present = set()
        for page in pages:
            for obj in page.get('Contents', []):
                present.add(store.rel(obj['Key']))
                if obj['Key'].endswith('/metadata.json'):
                    meta_files.append(obj)

        # Newest first
        meta_files.sort(key=lambda x: x['LastModified'], reverse=True)

        for meta_obj in meta_files:
            try:
                obj_resp = store.client.get_object(Bucket=store.bucket, Key=meta_obj['Key'])
                content = obj_resp['Body'].read().decode('utf-8')
                data = json.loads(content)
                folder = store.rel(meta_obj['Key']).rsplit('/', 1)[0]
                for field, name in (("video_url", "video.mp4"), ("actor_url", "actor.png")):
                    if f"{folder}/{name}" in present:
                        data[field] = store.public_url(f"{folder}/{name}")
                videos.append(data)
                if limit and len(videos) >= limit:
                    break
            except Exception as e:
                logger.error(f"Error reading metadata {meta_obj['Key']}: {e}")
                continue

    except Exception as e:
        logger.error(f"Failed to list video gallery: {e}")
        return []

    _video_gallery_cache["data"] = videos
    _video_gallery_cache["timestamp"] = now

    return videos[:limit] if limit else videos


def upload_job_artifacts(directory, job_id):
    """
    Upload all generated clips and metadata for a job to S3.
    """
    bucket_name = os.environ.get('AWS_S3_BUCKET', 'my-clips-bucket')
    
    if not os.path.exists(directory):
        return

    for filename in os.listdir(directory):
        # Upload .mp4 clips and the metadata JSON
        if (filename.endswith(".mp4") or filename.endswith(".json")) and not filename.startswith("temp_"):
            file_path = os.path.join(directory, filename)
            s3_key = f"{job_id}/{filename}"
            upload_file_to_s3(file_path, bucket_name, s3_key)


