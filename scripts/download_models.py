"""Download all model weights into the Hugging Face cache.

Kaspersky Anti-Virus "encrypted connections scanning" intermittently re-signs HTTPS
traffic with its own root certificate. Windows trusts that root; Python's certifi and the
Rust Xet client do not, which caused random CERTIFICATE_VERIFY_FAILED errors and broken
`hf download` files. This uses the Windows certificate store (truststore), plain HTTPS
instead of Xet, longer timeouts and retries. (src/common.py also injects truststore.)
"""

import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

import truststore

truststore.inject_into_ssl()

from huggingface_hub import snapshot_download

REPOS = [
    "unsloth/Qwen3.5-0.8B",
    "unsloth/Qwen3.5-2B",
    "unsloth/Qwen3.5-4B",
    "unsloth/gemma-4-E4B-it",
    "protectai/deberta-v3-base-prompt-injection-v2",
]

failed = []
for repo in sys.argv[1:] or REPOS:
    for attempt in range(1, 6):
        try:
            path = snapshot_download(repo, max_workers=4)
            print(f"OK   {repo} -> {path}", flush=True)
            break
        except Exception as e:
            print(f"RETRY {repo} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    else:
        failed.append(repo)

print("FAILED: " + ", ".join(failed) if failed else "ALL DONE", flush=True)
