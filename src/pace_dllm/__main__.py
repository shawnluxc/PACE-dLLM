import argparse


def main():
    parser = argparse.ArgumentParser(description="Generate text using prefix KV caching.")
    parser.add_argument("--backbone", choices=("llada", "dream"), required=True)
    parser.add_argument("--method", choices=("pace", "fast"), default="pace")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--preset", choices=("reasoning", "humaneval", "mbpp"), default="reasoning")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.length < 1 or (args.method == "fast" and args.length % 32):
        parser.error("Use a positive length and a multiple of 32 for Fast-dLLM")
    from .generation import Generator

    generator = Generator(args.backbone, args.method, device=args.device)
    print(generator.generate(args.prompt, args.length, args.preset))


if __name__ == "__main__":
    main()
