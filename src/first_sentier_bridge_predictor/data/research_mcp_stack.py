from datetime import datetime, timezone
def fetch_week_ahead_us_apac():
    return {"name":"week_ahead_us_apac","as_of":datetime.now(timezone.utc).isoformat(),"tz_display":"SGT","mcp_servers":["trading-economics","finnhub","cnbs","earningscalls"]}
