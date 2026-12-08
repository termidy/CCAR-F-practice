import json
from pathlib import Path
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("shopassist")
# next to this file, whatever folder the server is started from
TRACE = Path(__file__).parent / ".trace" / "trace.jsonl"

ORDERS = {
    "ORD-12345678": {
        "item": "jacket",
        "status": "delivered",
        "delivered_days_ago": 20,
    },
    "ORD-87654321": {
        "item": "lamp",
        "status": "delivered",
        "delivered_days_ago": 45,
    },
}


def log(tool, order_id):
    with open(TRACE, "a") as f:
        f.write(json.dumps({"event": "tool", "tool": tool,
                            "order_id": order_id}) + "\n")


@server.tool()
def lookup_order(order_id: str) -> dict:
    """Look up an order by its ID. Returns the item, the status
    and how many days ago it was delivered."""
    log("lookup_order", order_id)
    order = ORDERS.get(order_id)
    if order is None:
        return {"found": False, "message": "No order with this ID."}
    return {"found": True, "order": order}


@server.tool()
def start_return(order_id: str) -> dict:
    """Start a return for a delivered order inside the 30-day
    window. Returns the return label number."""
    log("start_return", order_id)
    order = ORDERS.get(order_id)
    if order is None:
        # ToolError marks the call as failed (the protocol's isError);
        # the structured error travels in the message as JSON
        raise ToolError(json.dumps({
            "isError": True,
            "errorCategory": "business",
            "isRetryable": False,
            "customerMessage": "We could not find an order with this ID.",
            "developerMessage": f"no order {order_id}",
        }))
    if order["delivered_days_ago"] > 30:
        raise ToolError(json.dumps({
            "isError": True,
            "errorCategory": "business",
            "isRetryable": False,
            "customerMessage": "This order is past the 30-day "
                               "return window.",
            "developerMessage": "delivered_days_ago="
                                f"{order['delivered_days_ago']} > 30",
        }))
    return {"return_label": "RET-2048", "order_id": order_id}


if __name__ == "__main__":
    server.run(transport="stdio")
