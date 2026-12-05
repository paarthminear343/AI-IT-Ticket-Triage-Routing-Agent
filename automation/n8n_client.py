"""
automation/n8n_client.py

Thin client for sending unresolved ticket records to the n8n webhook.
This file does NOT format notifications or handle logging -- that
logic lives inside the n8n workflow itself. This file's only job is
to package the ticket data and POST it.
"""

import requests

from config.settings import N8N_WEBHOOK_URL


def send_ticket_to_n8n(ticket_data: dict) -> bool:
    """
    Sends a ticket record to the n8n webhook via HTTP POST.

    Input:  ticket_data -- a dict containing whatever fields the n8n
            workflow needs (category, severity, team, channel, summary).
    Output: True if n8n responded successfully (2xx status), False
            otherwise. The caller (ui/app.py) can use this to show
            the user a success/failure message.
    """
    if not N8N_WEBHOOK_URL:
        # Fail loudly in the terminal rather than silently doing nothing --
        # a missing webhook URL is a config problem worth noticing.
        print("WARNING: N8N_WEBHOOK_URL is not set. Skipping n8n call.")
        return False

    try:
        response = requests.post(
            N8N_WEBHOOK_URL,
            json=ticket_data,
            timeout=10,
            # timeout=10: don't let a slow/unreachable webhook hang
            # the Streamlit app indefinitely.
        )
        response.raise_for_status()
        return True
    except requests.exceptions.RequestException as e:
        print(f"WARNING: Failed to send ticket to n8n: {e}")
        return False