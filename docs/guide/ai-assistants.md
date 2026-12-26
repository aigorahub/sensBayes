# Use sensBayes with an AI assistant

Start with the study design. Tell the assistant what each person saw and what they were asked to do. Include the response counts, whether people repeated the task, and the smallest sensory difference that would change your decision.

## Give the assistant the package reference

Share [llms.txt](https://aigorahub.github.io/sensBayes/llms.txt) or the [sensBayes skill](https://raw.githubusercontent.com/aigorahub/sensBayes/main/skills/sensbayes/SKILL.md) with your assistant. Both are available online when you install the package with pip or R. Ask the assistant to consult the [full reference](../llms-full.txt) for signatures and examples. If you cloned the repository, your coding assistant can also read `skills/sensbayes/SKILL.md` there. Check that the installed version has the functions before running code.

Use invented or de-identified counts when developing the analysis. Keep assessor identifiers, proprietary formulations, and unpublished results in the local project if they cannot be shared with the assistant.

## Prompts you can adapt

> We tested a reformulation with a triangle test. Each assessor chose the odd sample once. There were 9 correct answers out of 30. Our action standard is d-prime 1. Show me Python code for both posterior probabilities and the exact forced-choice comparison. Explain what we can conclude about parity.

> I have a new Tetrad result and three past studies from the same product category. Help me check comparability before using the past tests for an internal R&D decision. Give me R code for the prior conflict check, prior effective sample size, and a fit with the new counts alone.

> Assessors ranked every product they saw from least to most preferred. Some saw different subsets. Fit the aggregate human data with Bayesian and maximum likelihood methods. Then add this weighted ranking forecast and show whether the conclusion changes across weights of 0, 0.25, and 1.

If your assistant cannot execute code, ask it to give you the code and a way to check the output. Report measured probabilities from the executed fit.

## Check the proposed analysis

Start with Tier 1 for unreplicated discrimination and for two- or three-product aggregate rankings with equal dependency. If your fit uses a sampler, inspect R-hat, effective sample sizes, and divergences before making a decision. For rankings, confirm the direction and whether each row includes all products the assessor saw. If the maximum likelihood fit is separated or disconnected, ask what the data still identify.

Read `interpret()` alongside the detailed output. Confirm that both posterior probabilities use the agreed action standard. A large difference-test p-value leaves the parity question open. If using past studies, compare with a fit based on the new counts alone, and check how much weight the old studies carry. Use historical borrowing for internal R&D decisions only. For soft rankings, compare the human-only fit with positive weights before acting.

Open the local dashboard if you want to check the assistant's code against the same counts. [Dashboard guide](dashboards.md)
