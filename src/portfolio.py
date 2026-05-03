def portfolio_recommendation(results):

    sorted_stocks = sorted(
        results.items(),
        key=lambda x: x[1]["confidence"],
        reverse=True
    )

    print("\n📊 Portfolio Suggestions:")

    for stock, data in sorted_stocks:
        print(f"{stock} → {data['decision']} ({data['confidence']}%)")