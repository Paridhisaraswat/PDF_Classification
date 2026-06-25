def save_csv(results_df, output_path: str):
    results_df.to_csv(output_path, index=False)
    print(f"\n[exporter] Results saved → {output_path}")
    print(results_df.to_string(index=False))