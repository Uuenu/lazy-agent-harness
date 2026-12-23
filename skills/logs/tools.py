def log_search(args, ctx):
    return ctx.log_search(args["file"], args["pattern"], args.get("max_results", 200))
