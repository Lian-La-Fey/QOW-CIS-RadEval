import argparse
import json
import time

from pathlib import Path

from src.rref.config import (
    AppConfig, 
    BatchConfig,
    CrimsonConfig, 
    GenerationConfig, 
    IOConfig, 
    ModelConfig, 
    ProviderConfig
)
from src.rref.scenarios.factory import get_scenario
from src.rref.utils.metrics import GPUSampler, build_summary, write_summary

def parse_arguments():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--provider", 
        type=str, 
        default="llama_server",
        choices=["llama_cpp_python", "llama_server", "openai", "openrouter"]
    )

    parser.add_argument(
        "--model_name", 
        type=str, 
        default=None,
        help="Model name for API providers (e.g., gpt-5.6-sol, openai/gpt-5.6-sol for OpenRouter)"
    )

    parser.add_argument(
        "--api_key_env", 
        type=str, 
        default=None,
        help="The environment variable name where the API key is located (ex: OPENAI_API_KEY). If not specified, the provider default is used."
    )

    parser.add_argument(
        "--base_url", 
        type=str, 
        default=None,
        help="Base URL for OpenAI-compatible APIs"
    )

    parser.add_argument(
        "--openrouter_providers",
        type=str,
        default=None,
        help="OpenRouter only: comma-separated provider slugs allowed to serve requests "
             "(e.g. 'openai,azure'). Responses from any other provider stop the run."
    )

    parser.add_argument(
        "--raw_completion",
        action="store_true",
        help="Skip the chat template for llama_server; send raw to /v1/completions.",
    )
    
    parser.add_argument("--repo_id", type=str, default=None)
    parser.add_argument("--filename", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--input_path", default="./data/sample_report_pairs.csv")
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--output_format", default="json")
    parser.add_argument("--prompts_dir", default="./prompts")
    
    parser.add_argument(
    "--prompt_template",
        type=str,
        default=None,
        help="Name of the custom prompt template file (used only with --scenario custom_single_prompt)"
    )
    
    parser.add_argument("--report_id_column", default="report_id")
    parser.add_argument("--reference_column", default="reference_report")
    parser.add_argument("--candidate_column", default="candidate_report")
    
    parser.add_argument("--n_ctx", type=int, default=65536)
    parser.add_argument("--max_tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument(
        "--enable_thinking",
        action="store_true",
        help="Enable reasoning/thinking mode for the model."
    )
    parser.add_argument(
        "--reasoning_effort",
        type=str,
        default=None,
        choices=["none", "minimal", "low", "medium", "high", "max"],
        help="Reasoning effort level."
    )
    
    parser.add_argument(
        "--use_batch",
        action="store_true",
        help="If enabled: if the provider supports the native batch API, it will use that; otherwise, it will use parallel requests via the thread pool."
    )
    parser.add_argument(
        "--max_workers", 
        type=int, 
        default=4, 
        help="The number of concurrent requests in the thread pool when native batching is not supported."
    )
    parser.add_argument(
        "--poll_interval", 
        type=int, 
        default=30, 
        help="Native batch API job durumu kontrol aralığı (saniye)."
    )
    parser.add_argument(
        "--completion_window", 
        type=str, 
        default="24h", 
        help="The completion_window value in the OpenAI Batch API."
    )
    
    parser.add_argument(
        "--scenario",
        type=str,
        choices=["custom_single_prompt", "crimson"],
        default="custom_single_prompt",
        help="Selects which scenario to run."
    )
    
    head_tail_group = parser.add_mutually_exclusive_group()
    head_tail_group.add_argument(
        "--head",
        type=int,
        default=None,
        help="Process only the first N records (cannot be used with --tail)."
    )
    head_tail_group.add_argument(
        "--tail",
        type=int,
        default=None,
        help="Process only last N records (cannot be used with --head)."
    )
    
    # default="./schemas/crimson_output_schema.json",
    parser.add_argument(
        "--output_schema_path",
        type=str,
        default=None,
        help="Optional: Constraints LLM specified json schema"
    )

    parser.add_argument(
        "--save_every",
        type=int,
        default=None,
        help="Save results to output_path every N processed records (sequential/thread-pool only)."
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="If a file already exists in the 'output_path', it will skip records with valid raw output"
             "and process only the missing ones (matched based on the 'report_id_column')."
    )
    parser.add_argument(
        "--raw_output_column",
        default="llm_custom_raw",
        help="The column name to which the LLM’s raw output will be written."
    )
    parser.add_argument(
        "--parsed_output_column",
        default="llm_custom_parsed",
        help="The column name into which the JSON extracted from the raw output will be written."
    )

    parser.add_argument(
        "--crimson_include_significance_examples",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Crimson: Include significance examples to the prompt. (--no-... with disable).",
    )
    parser.add_argument(
        "--crimson_include_attribute_guidelines",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Crimson: Include attribute severity guideline to the prompt.",
    )
    parser.add_argument(
        "--crimson_include_context_guidelines",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Crimson: Include context guideline to the prompt.",
    )
    
    args = parser.parse_args()
    
    if args.scenario == "custom_single_prompt" and not args.prompt_template:
        parser.error("--prompt_template is mandatory because --scenario custom_single_prompt is selected.")
    
    return args

def _build_default_output_filename(args) -> str:
    if args.provider == "llama_server":
        if args.model_name:
            model_stem = args.model_name
        elif args.model_path:
            model_stem = Path(args.model_path).stem
        else:
            model_stem = "llama_server"
    elif args.model_path:
        model_stem = Path(args.model_path).stem
    else:
        model_stem = (
            Path(args.filename).stem
            if args.filename
            else (args.model_name or args.provider)
        )

    parts = [model_stem, args.scenario]
    if args.prompt_template:
        parts.append(Path(args.prompt_template).stem)
    parts.append(Path(args.input_path).stem)

    return "___".join(parts) + f".{args.output_format}"

def main():
    args = parse_arguments()
    
    if args.output_path is None:
        args.output_path = str(Path(args.output_dir) / _build_default_output_filename(args))
        
    output_schema = None
    if args.output_schema_path:
        schema_path = Path(args.output_schema_path)
        if schema_path.exists():
            with open(schema_path, "r", encoding="utf-8") as f:
                output_schema = json.load(f)
        else:
            raise FileNotFoundError(f"Output schema not found: {schema_path}")
        
    provider_cfg = ProviderConfig(
        provider=args.provider,
        model_name=args.model_name,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        raw_completion=args.raw_completion,
        allowed_providers=(
            [p.strip() for p in args.openrouter_providers.split(",") if p.strip()]
            if args.openrouter_providers else None
        ),
    )
    
    io_cfg = IOConfig(
        input_path=args.input_path,
        output_path=args.output_path,
        report_id_column=args.report_id_column,
        reference_column=args.reference_column,
        candidate_column=args.candidate_column,
        output_dir=args.output_dir,
        output_format=args.output_format,
        head=args.head,
        tail=args.tail,
        save_every=args.save_every,
        resume=args.resume,
        raw_output_column=args.raw_output_column,
        parsed_output_column=args.parsed_output_column,
    )
    
    model_config = ModelConfig(
        repo_id=args.repo_id,
        filename=args.filename,
        model_path=args.model_path,
        n_ctx=args.n_ctx,
        verbose=args.verbose
    )
    
    gen_config = GenerationConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
        reasoning_effort=args.reasoning_effort,
        enable_thinking=args.enable_thinking,
        output_schema=output_schema,
    )

    batch_config = BatchConfig(
        enabled=args.use_batch,
        max_workers=args.max_workers,
        poll_interval_seconds=args.poll_interval,
        completion_window=args.completion_window,
    )
    
    crimson_cfg = CrimsonConfig(
        include_significance_examples=args.crimson_include_significance_examples,
        include_attribute_guidelines=args.crimson_include_attribute_guidelines,
        include_context_guidelines=args.crimson_include_context_guidelines,
    )

    app_config = AppConfig(
        io=io_cfg,
        model=model_config,
        provider=provider_cfg,
        generation=gen_config,
        batch=batch_config,
        crimson=crimson_cfg,
        prompts_dir=args.prompts_dir,
        scenario=args.scenario,
        custom_prompt_template=args.prompt_template,
    )
    
    scenario = get_scenario(app_config)

    # OpenRouter (remote API): no GPU sampling and no .metrics.json file.
    if args.provider == "openrouter":
        scenario.run()
        return

    sampler = GPUSampler(interval=2.0)
    sampler.start()
    t0 = time.perf_counter()
    try:
        scenario.run()
    finally:
        wall = time.perf_counter() - t0
        sampler.stop()
        summary = build_summary(
            requests=getattr(scenario.engine, "request_metrics", []),
            wall_seconds=wall,
            gpu=sampler.summary(),
            extra={
                "model_name": args.model_name or (Path(args.model_path).stem if args.model_path else args.filename),
                "scenario": args.scenario,
                "n_ctx": args.n_ctx,
                "max_tokens": args.max_tokens,
                "max_workers": args.max_workers,
                "input_path": args.input_path,
            },
        )
        metrics_path = Path(args.output_path).with_suffix(".metrics.json")
        write_summary(metrics_path, summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    
if __name__ == "__main__":
    main()