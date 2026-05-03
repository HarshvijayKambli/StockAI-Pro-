def portfolio_optimizer(results):
    total_conf = sum([v["confidence"] for v in results.values()])

    allocation = {}

    for stock, data in results.items():
        weight = data["confidence"] / total_conf
        allocation[stock] = round(weight * 100, 2)

    return allocation