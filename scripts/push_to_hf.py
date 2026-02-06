#!/usr/bin/env python3
import argparse
import pathlib
import shutil

from huggingface_hub import HfApi


def ensure_model_card(local_dir):
    local_readme = local_dir / "README.md"
    template = pathlib.Path("hf/README_model_card_template.md")
    if not local_readme.exists() and template.exists():
        shutil.copyfile(str(template), str(local_readme))
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Upload local FRAI-Judge checkpoint folder to Hugging Face.")
    parser.add_argument("--local-dir", required=True, help="Local model directory")
    parser.add_argument("--repo-id", required=True, help="HF repo id, e.g. sebuzdugan/frai-judge-v0.1")
    parser.add_argument("--token", default=None, help="HF token (or use HF_TOKEN env)")
    parser.add_argument("--private", action="store_true", help="Create private repo")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--commit-message", default="Upload FRAI-Judge model artifacts")
    args = parser.parse_args()

    local_dir = pathlib.Path(args.local_dir)
    if not local_dir.exists():
        raise FileNotFoundError("Local directory not found: %s" % local_dir)

    card_created = ensure_model_card(local_dir)

    api = HfApi(token=args.token)
    api.create_repo(repo_id=args.repo_id, private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=args.repo_id,
        repo_type="model",
        revision=args.revision,
        commit_message=args.commit_message,
    )
    print("Uploaded %s to https://huggingface.co/%s" % (local_dir, args.repo_id))
    if card_created:
        print("Model card was created from template at hf/README_model_card_template.md")


if __name__ == "__main__":
    main()
