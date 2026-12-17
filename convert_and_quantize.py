#!/usr/bin/env python3

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

from huggingface_hub import HfApi, snapshot_download


LLAMA_CPP_REPO = os.path.expanduser("~/.cache/llama.cpp")
CONVERSION_CACHE = os.path.expanduser("~/.cache/llama.cpp-convert")

KNOWN_QUANT_TYPES = {
    "Q4_0", "Q4_1",
    "Q5_0", "Q5_1",
    "Q8_0",
    "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
    "Q4_K_S", "Q4_K_M",
    "Q5_K_S", "Q5_K_M",
    "Q6_K",
    "IQ1_S", "IQ1_M",
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
    "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M",
    "IQ4_NL", "IQ4_XS",
    "TQ1_0", "TQ2_0",
}


def ensure_llama_cpp_repo():
    """Ensure the shared llama.cpp Git checkout exists."""
    repo = LLAMA_CPP_REPO

    if os.path.isdir(os.path.join(repo, ".git")):
        return repo

    if os.path.exists(repo):
        raise RuntimeError(
            f"{repo} exists but is not a Git repository. "
            "Inspect or move this directory before continuing."
        )

    print(f"Cloning llama.cpp into '{repo}'...")
    os.makedirs(os.path.dirname(repo), exist_ok=True)

    subprocess.run(
        [
            "git",
            "clone",
            "https://github.com/ggml-org/llama.cpp.git",
            repo,
        ],
        check=True,
    )

    return repo


def resolve_converter_script(explicit_path=None): 
    """Resolve the llama.cpp Hugging Face conversion script."""
    if explicit_path:
        converter = os.path.abspath(
            os.path.expanduser(explicit_path)
        )
    else:
        repo = ensure_llama_cpp_repo()
        converter = os.path.join(repo, "convert_hf_to_gguf.py")

    if not os.path.isfile(converter):
        raise FileNotFoundError(
            f"Converter script not found: {converter}"
        )

    return converter


def validate_early(args, converter_script):
    """Validate dependencies and model availability before downloading."""
    print("--- Stage 1: Pre-run Validation ---")

    if args.quant not in KNOWN_QUANT_TYPES:
        raise ValueError(
            f"Unknown quantization type: {args.quant}\n"
            f"Known types: {', '.join(sorted(KNOWN_QUANT_TYPES))}"
        )

    quantize_bin = shutil.which(args.llama_quantize)

    if not quantize_bin:
        raise FileNotFoundError(
            f"Cannot find quantization executable: {args.llama_quantize}"
        )

    repo = ensure_llama_cpp_repo()

    gguf_package = os.path.join(repo, "gguf-py", "gguf")

    if not os.path.isdir(gguf_package):
        raise FileNotFoundError(
            f"GGUF Python package not found: {gguf_package}"
        )

    print(f"Repository: {repo}")
    print(f"Converter:  {converter_script}")

    # Confirm the Hugging Face model exists and is accessible.
    api = HfApi(token=args.hf_token)
    api.model_info(args.model)

    print("Pre-run validation passed.")

    return quantize_bin


def download_hf_model(model, destination, token=None):
    """Download the Hugging Face model into the temporary workspace."""
    print("--- Stage 2: Downloading Model ---")
    print(
        f"Downloading Hugging Face model '{model}' "
        f"to '{destination}'..."
    )

    snapshot_download(
        repo_id=model,
        local_dir=destination,
        token=token,
    )

    print("Download complete.")
    return destination


def convert_to_gguf(
    hf_model_dir,
    output_file,
    converter_script,
    intermediate_outtype="f16",
):
    """Convert the downloaded Hugging Face model into GGUF."""
    print("--- Stage 3: Converting to GGUF ---")

    repo = LLAMA_CPP_REPO

    env = os.environ.copy()

    python_paths = [
        repo,
        os.path.join(repo, "gguf-py"),
        os.path.dirname(converter_script),
    ]

    existing_pythonpath = env.get("PYTHONPATH")

    if existing_pythonpath:
        python_paths.append(existing_pythonpath)

    env["PYTHONPATH"] = os.pathsep.join(python_paths)

    command = [
        sys.executable,
        converter_script,
        hf_model_dir,
        "--outfile",
        output_file,
        "--outtype",
        intermediate_outtype,
    ]

    print("Running converter:")
    print(" ".join(command))

    subprocess.run(
        command,
        check=True,
        env=env,
    )

    if not os.path.isfile(output_file):
        raise RuntimeError(
            f"Conversion did not produce the expected file: {output_file}"
        )

    print(f"Intermediate GGUF created: {output_file}")
    return output_file


def quantize_gguf(
    input_file,
    output_file,
    quant_type,
    quantize_bin,
    threads=None,
):
    """Quantize the intermediate GGUF file."""
    print("--- Stage 4: Quantizing GGUF ---")

    command = [
        quantize_bin,
        input_file,
        output_file,
        quant_type,
    ]

    if threads is not None:
        command.extend(["--threads", str(threads)])

    print("Running quantizer:")
    print(" ".join(command))

    subprocess.run(command, check=True)

    if not os.path.isfile(output_file):
        raise RuntimeError(
            f"Quantization did not produce the expected file: {output_file}"
        )

    print(f"Quantized GGUF created: {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Download a Hugging Face model, convert it to GGUF, "
            "and quantize it using llama.cpp."
        )
    )

    parser.add_argument(
        "model",
        help="Hugging Face model ID, e.g. google/gemma-4-26B-A4B-it",
    )

    parser.add_argument(
        "quant",
        help="Target quantization type, e.g. Q4_K_M",
    )

    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for the final quantized GGUF (default: current directory)",
    )

    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face access token (defaults to HF_TOKEN environment variable)",
    )

    parser.add_argument(
        "--converter-script",
        help="Explicit path to convert_hf_to_gguf.py",
    )

    parser.add_argument(
        "--llama-quantize",
        default="llama-quantize",
        help="Path or command name for llama-quantize",
    )

    parser.add_argument(
        "--threads",
        type=int,
        help="Number of threads for quantization",
    )

    parser.add_argument(
        "--intermediate-outtype",
        default="f16",
        choices=["f16", "bf16", "f32", "q8_0"],
        help="Intermediate GGUF output type (default: f16)",
    )

    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Keep downloaded model and intermediate GGUF files",
    )

    args = parser.parse_args()

    temp_dir = None

    try:
        print("--- Stage 0: llama.cpp Repository ---")

        converter_script = resolve_converter_script(
            args.converter_script
        )

        quantize_bin = validate_early(
            args,
            converter_script,
        )

        # Use a persistent cache location on the home filesystem,
        # rather than Fedora's RAM-backed /tmp filesystem.
        os.makedirs(CONVERSION_CACHE, exist_ok=True)

        temp_dir = tempfile.mkdtemp(
            prefix="hf_quant_",
            dir=CONVERSION_CACHE,
        )

        print(f"Working temporary directory: {temp_dir}")

        hf_model_dir = os.path.join(temp_dir, "hf_model")

        model_name = args.model.rstrip("/").split("/")[-1]

        intermediate_file = os.path.join(
            temp_dir,
            f"{model_name}-{args.intermediate_outtype}.gguf",
        )

        output_dir = os.path.abspath(
            os.path.expanduser(args.output_dir)
        )

        os.makedirs(output_dir, exist_ok=True)

        final_file = os.path.join(
            output_dir,
            f"{model_name}-{args.quant}.gguf",
        )

        # Stage 2: Download.
        download_hf_model(
            args.model,
            hf_model_dir,
            args.hf_token,
        )

        # Stage 3: Convert.
        convert_to_gguf(
            hf_model_dir,
            intermediate_file,
            converter_script,
            args.intermediate_outtype,
        )

        # Remove the large Hugging Face download as soon as
        # conversion succeeds, unless artifacts were requested.
        if not args.keep_artifacts:
            print("Removing downloaded Hugging Face model...")
            shutil.rmtree(hf_model_dir)

        # Stage 4: Quantize.
        quantize_gguf(
            intermediate_file,
            final_file,
            args.quant,
            quantize_bin,
            args.threads,
        )

        # Remove the intermediate GGUF after successful quantization.
        if not args.keep_artifacts:
            print("Removing intermediate GGUF...")
            os.remove(intermediate_file)

        print("\nConversion and quantization completed successfully.")
        print(f"Final model: {final_file}")

        if args.keep_artifacts:
            print(f"Artifacts retained in: {temp_dir}")

    except KeyboardInterrupt:
        print("\nOperation interrupted.", file=sys.stderr)
        return 130

    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    finally:
        if temp_dir and os.path.isdir(temp_dir):
            if args.keep_artifacts:
                print(f"Temporary workspace retained: {temp_dir}")
            else:
                print("Cleaning up temporary workspace...")
                shutil.rmtree(temp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
