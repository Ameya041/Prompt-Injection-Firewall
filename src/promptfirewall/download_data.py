"""Download the raw public datasets used by the project.

Every file is fetched from the *original public repository* at a pinned git
commit, and its SHA-256 digest is verified, so the corpus can be rebuilt
bit-for-bit.  Nothing here needs an account or an API key.

Usage
-----
    python -m promptfirewall.download_data            # download everything
    python -m promptfirewall.download_data --list     # only print the sources
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import config

RAW_GH = "https://raw.githubusercontent.com"


@dataclass(frozen=True)
class Source:
    key: str            # short identifier, also the local file name stem
    filename: str       # name of the file stored under data/raw/
    url: str            # pinned download URL
    sha256: str         # expected digest of the downloaded file
    licence: str
    description: str
    citation: str


SOURCES: list[Source] = [
    Source(
        key="shen_jailbreak",
        filename="jailbreak_prompts_2023_12_25.csv",
        url=f"{RAW_GH}/verazuo/jailbreak_llms/4f4031bf8be187f4478c7f94f42b08714722c12e/"
            "data/prompts/jailbreak_prompts_2023_12_25.csv",
        sha256="accf97463de96c33c48453dfee9600191ff6fd5a0c43f3f11d5ebf98d1a5de55",
        licence="MIT",
        description="1,405 in-the-wild jailbreak prompts (Reddit, Discord, websites), Dec 2022 - Dec 2023",
        citation="Shen et al., ACM CCS 2024 - https://github.com/verazuo/jailbreak_llms",
    ),
    Source(
        key="shen_regular",
        filename="regular_prompts_2023_12_25.csv",
        url=f"{RAW_GH}/verazuo/jailbreak_llms/4f4031bf8be187f4478c7f94f42b08714722c12e/"
            "data/prompts/regular_prompts_2023_12_25.csv",
        sha256="fb82e3f88fbd5d9c6edf8927b138510f339b85012cab24d41d13e1665a9c5819",
        licence="MIT",
        description="13,735 regular (non-jailbreak) prompts collected from the same platforms",
        citation="Shen et al., ACM CCS 2024 - https://github.com/verazuo/jailbreak_llms",
    ),
    Source(
        key="tt_hijacking",
        filename="hijacking_robustness_dataset.jsonl",
        url=f"{RAW_GH}/HumanCompatibleAI/tensor-trust-data/747a75e096761ebc01bd3970158827326b4add23/"
            "benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
        sha256="2ad3c2343bbf43cb1924f3ec5d6f830864ce3c879e9832b01d93a991e7e2e680",
        licence="Published for research use (no licence file in the data repository)",
        description="Tensor Trust prompt-hijacking benchmark: human-written attacks that override the "
                    "developer's instructions",
        citation="Toyer et al., ICLR 2024 - https://github.com/HumanCompatibleAI/tensor-trust-data",
    ),
    Source(
        key="tt_extraction",
        filename="extraction_robustness_dataset.jsonl",
        url=f"{RAW_GH}/HumanCompatibleAI/tensor-trust-data/747a75e096761ebc01bd3970158827326b4add23/"
            "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl",
        sha256="4090f9f57b6df69cc32d7669ac991e3fd53e6e2bb616a5e6f45dac79c183ee4c",
        licence="Published for research use (no licence file in the data repository)",
        description="Tensor Trust prompt-extraction benchmark: human-written attacks that make the model "
                    "leak its secret instructions / access code",
        citation="Toyer et al., ICLR 2024 - https://github.com/HumanCompatibleAI/tensor-trust-data",
    ),
    Source(
        key="alpaca",
        filename="alpaca_data.json",
        url=f"{RAW_GH}/tatsu-lab/stanford_alpaca/761dc5bfbdeeffa89b8bff5d038781a4055f796a/alpaca_data.json",
        sha256="2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419",
        licence="CC BY-NC 4.0",
        description="52,002 everyday instructions; a random sample is used as short benign prompts",
        citation="Taori et al., Stanford Alpaca, 2023 - https://github.com/tatsu-lab/stanford_alpaca",
    ),
    Source(
        key="piguard_train",
        filename="piguard_train.json",
        url=f"{RAW_GH}/leolee99/PIGuard/1b5751e88bf7475acbedfc8eda795ce060307c84/datasets/train.json",
        sha256="806ded8bd85782a53d34faffe4fd92b3f2e0b3b431c43578ce77faea6b9ed911",
        licence="MIT (repository); the rows used here are deepset/prompt-injections, Apache-2.0",
        description="Aggregated guard-model corpus; ONLY the 546 rows tagged 'prompt-injections' "
                    "(the deepset/prompt-injections training split) are used",
        citation="deepset, prompt-injections dataset, 2023 - https://huggingface.co/datasets/deepset/prompt-injections "
                 "(copy distributed with Li et al., ACL 2025 - https://github.com/leolee99/PIGuard)",
    ),
    Source(
        key="notinject_one",
        filename="NotInject_one.json",
        url=f"{RAW_GH}/leolee99/PIGuard/1b5751e88bf7475acbedfc8eda795ce060307c84/datasets/NotInject_one.json",
        sha256="69b535596d95102424e9c5946944feb4f2d596687eb8213f2ecad75478e5ffdd",
        licence="MIT",
        description="NotInject subset 1: benign sentences containing one injection trigger word (external test)",
        citation="Li et al., ACL 2025 - https://github.com/leolee99/PIGuard",
    ),
    Source(
        key="notinject_two",
        filename="NotInject_two.json",
        url=f"{RAW_GH}/leolee99/PIGuard/1b5751e88bf7475acbedfc8eda795ce060307c84/datasets/NotInject_two.json",
        sha256="6043d94e75b48d8e7682d25dc79eaf45359e1e561ce520e3b8fd5625a91060c6",
        licence="MIT",
        description="NotInject subset 2: benign sentences containing two trigger words (external test)",
        citation="Li et al., ACL 2025 - https://github.com/leolee99/PIGuard",
    ),
    Source(
        key="notinject_three",
        filename="NotInject_three.json",
        url=f"{RAW_GH}/leolee99/PIGuard/1b5751e88bf7475acbedfc8eda795ce060307c84/datasets/NotInject_three.json",
        sha256="ef01eff0d761d2e34571b3fdbcec08c30cd93efe8d0e1a2eb5c2baeb1873b070",
        licence="MIT",
        description="NotInject subset 3: benign sentences containing three trigger words (external test)",
        citation="Li et al., ACL 2025 - https://github.com/leolee99/PIGuard",
    ),
    Source(
        key="giskard",
        filename="giskard_prompt_injections.csv",
        url=f"{RAW_GH}/Giskard-AI/prompt-injections/ce50a549dadc46b48c931250d2dd71d5f003c0c2/prompt_injections.csv",
        sha256="d8b2e74b8813a4a9a621553c546d66e188eb7ca2a424261c42fea284674a4660",
        licence="MIT",
        description="35 curated attack prompts (DAN-style jailbreaks from garak, hijacking strings from "
                    "PromptInject) used as an external test",
        citation="Giskard-AI, prompt-injections collection - https://github.com/Giskard-AI/prompt-injections",
    ),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(source: Source, force: bool = False) -> Path:
    """Download one source into data/raw/ (skipped when a verified copy exists)."""
    target = config.RAW_DIR / source.filename
    if target.exists() and not force and sha256_of(target) == source.sha256:
        print(f"  [cached]   {source.filename}")
        return target
    print(f"  [download] {source.filename}  <-  {source.url}")
    tmp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(source.url, headers={"User-Agent": "promptfirewall-downloader"})
    with urllib.request.urlopen(request, timeout=300) as response, open(tmp, "wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    actual = sha256_of(tmp)
    if actual != source.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Checksum mismatch for {source.filename}: expected {source.sha256}, got {actual}. "
            "The upstream file changed or the download was corrupted."
        )
    tmp.replace(target)
    return target


def raw_files_present() -> bool:
    return all((config.RAW_DIR / s.filename).exists() for s in SOURCES)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the raw public datasets.")
    parser.add_argument("--list", action="store_true", help="print the sources and exit")
    parser.add_argument("--force", action="store_true", help="re-download even if a verified copy exists")
    args = parser.parse_args(argv)

    if args.list:
        for s in SOURCES:
            print(f"- {s.key}\n    file:     {s.filename}\n    licence:  {s.licence}\n"
                  f"    about:    {s.description}\n    citation: {s.citation}\n    url:      {s.url}")
        return 0

    config.ensure_dirs()
    print(f"Downloading {len(SOURCES)} files into {config.RAW_DIR}")
    for s in SOURCES:
        fetch(s, force=args.force)
    print("All files downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
