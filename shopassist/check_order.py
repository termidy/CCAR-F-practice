"""Look up one order for the order-check skill. The skill may run only this script.

    python check_order.py ORD-87654321
"""
import json
import re
import sys

from mcp_server import lookup_order

if len(sys.argv) != 2 or not re.fullmatch(r"ORD-\d{8}", sys.argv[1]):
    print(json.dumps({"found": False, "message": "Give one order ID like ORD-12345678."}))
    sys.exit(1)
print(json.dumps(lookup_order(sys.argv[1])))
