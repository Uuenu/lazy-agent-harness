def incident_next(args, ctx):
    return ctx.incident_next()


def incident_close(args, ctx):
    return ctx.incident_close(args["incident_id"], args["error_code"])
