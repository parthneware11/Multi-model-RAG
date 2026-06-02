def build_context(results, query):
    context = f"User Query: {query}\n\n"
    for r in results[:3]:
        context += f"""
        Product: {r['name']}
        Price: {r['price']}
        Specs: {r['description']}
        Link: {r['url']}
        """
    return context