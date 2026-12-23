def config_get(args, ctx):
    return ctx.config_get(args["key"])


def config_set(args, ctx):
    return ctx.config_set(args["key"], args["value"])
