Since the original dataset is extremely large, fine tuning was done using 20% of the original data, along with 2% of the original data used for testing (these can be found under /used data).
fact_vs_opinion_train.py trains the Gemma2 2b model to correctly classify fact vs opinion statements, using the data '/used data/train_20per.csv'.
The fine tuned model produced is found under \resulta\trained adapter.
fact_vs_opinion_inference.py includes inference scripts for both the pre and post fine tuned model.
Prompt engineering was done in order to optimize results of statement classification, in this phase we decided to add to the prompts:
	- examples of a fact statement and an opinion statement along with an explantion of this classification
	- a request for the model to explain its choice for each classification
Prompts were also re-iterated in 3 forms, with the final classification determined by majority vote.
By comparing
	\resulta\inference results\pretrained\fact_opinion_eval_pretrained.txt
	with
	\resulta\inference results\trained\fact_opinion_eval_trained.txt
we can see overall prediction accuracy has been improved by training.