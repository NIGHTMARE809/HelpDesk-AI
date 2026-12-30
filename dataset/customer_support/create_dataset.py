
import csv
import random
from pathlib import Path

# -----------------------------
# CONFIGURATION
# -----------------------------

random.seed(42)

OUTPUT_FILE = Path(__file__).parent / "customer_support.csv"

# -----------------------------
# CUSTOMER SUPPORT DATA
# -----------------------------

data = {
    "Orders and Delivery": [
        (
            "track my order",
            "You can track your order from the Orders section of your account. Select the order to view its latest status."
        ),
        (
            "a delayed order",
            "Your order may be delayed because of processing or transportation issues. Check the tracking page for the latest update."
        ),
        (
            "a missing order",
            "Please check the delivery status and confirm the delivery address. If the order is marked delivered but is missing, contact customer support."
        ),
        (
            "change my delivery address",
            "Address changes may only be possible before an order is dispatched. Contact customer support with your order details."
        ),
        (
            "cancel an order",
            "You may be able to cancel an order before it is dispatched. Open the Orders section and check whether cancellation is available."
        ),
        (