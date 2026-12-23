def runbook_open(args, ctx):
    return ctx.runbook_open()


def runbook_lookup(args, ctx):
    return ctx.runbook_lookup(args["error_code"])
