def explain_verification(result):
    verdict = result["verdict"]
    if verdict == "SUPPORTED":
        summary = "The verifier found evidence that semantically entails this claim."
    elif verdict == "CONTRADICTED":
        summary = "The verifier found evidence that semantically conflicts with this claim."
    else:
        summary = "The retrieved evidence does not confidently support or contradict this claim."
    evidence = result.get("evidence", [])
    if evidence:
        first = evidence[0]
        summary += f" Best evidence: {first['source']}, page {first['page']} (retrieval similarity {first['similarity']:.3f})."
    return summary
