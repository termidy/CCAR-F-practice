---
name: order-check
description: Check whether an order can still be returned. Use when someone asks about returning a specific order ID.
allowed-tools: Bash(python check_order.py *)
---
Given an order ID:
1. Run `python check_order.py <ORDER_ID>` from the project folder.
2. If found, say how many days ago it was delivered and whether that is inside the 30-day return window.
3. If not found, say so and ask for the correct ID. Do not guess.
