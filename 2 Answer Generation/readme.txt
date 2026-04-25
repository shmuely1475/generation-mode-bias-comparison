We input the prompts created in the previous step into Gemma 2-2B.
The model's output for each prompt is saved under /results (generation was done separetly for easier handling, results are concatenated into a single file).
Results have then been cleaned and pre-processed in preparation for sentiment analysis, and can be found under 'results/clean_results.jsonl'