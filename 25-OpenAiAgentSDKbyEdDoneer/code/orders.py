from pydantic import BaseModel

class Order(BaseModel):
    customer_id: str
    item: str
    total_price: float
    status: str


def group_orders_by_customer_id(orders: list[Order]) -> dict:
    """Group orders by customer_id, returning a dictionary with customer_id as keys and lists of orders as values."""

    customer_ids = {order.customer_id for order in orders} ##Set comprehension:Extract unique customer IDs
    grouped = dict.fromkeys(customer_ids, []) ##dict.fromkeys():Initializes dictionary keys with the same value reference. here is the problem, all keys point to the same list object. So when you append to one key's list, it affects all keys.
    ##grouped = {customer_id: [] for customer_id in customer_ids} ##Dictionary comprehension : creates a new list for each customer_id, ensuring that each key has its own separate list. above line of code should be replaced with this line to avoid the issue of shared references.
    for order in orders:
        grouped[order.customer_id].append(order)
    return grouped