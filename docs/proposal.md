# Project Proposal: Know When to Defer

Small LLMs for laboratory safety questions.

## 1. Motivation

The LabSafety Bench authors surveyed graduate researchers and found that more than 10% regularly use LLMs for experiment design, and more than 30% trust the suggestions to a moderate or high degree [1]. That is worrying because the models are often wrong on safety: none of the models they tested crossed 70% on hazard identification. A bad suggestion about which chemicals can be mixed, what protection to wear, or what to do after a spill can hurt someone, and the answer usually reads as if the model is sure.

Most work on this topic reports one number, accuracy. We think that misses the point for safety. A model that gets 70% right but can say "I am not sure" on most of the rest is more useful in a lab than one with 75% accuracy that answers everything. The question we care about is whether a model can tell when it is likely to be wrong.

We restrict ourselves to small open models. A department or a lab can host these on its own machines, which matters for cost and privacy. They are also the weakest models, so they need this kind of safeguard the most.

## 2. Problem statement

For a given lab-safety question, the system should either give a correct answer or clearly say that it is deferring to a human. We want as few confident wrong answers as possible, while still answering a reasonable share of the questions. Everything should run on open models of at most 8B parameters and on small GPUs.

## 3. Proposed approach

A sequence of four steps:

1. A small model (Qwen2.5-1.5B or 3B) reads the question. If its confidence is above a threshold, it answers.
2. If not, the system looks up relevant safety information, such as hazard and reactivity data for the chemicals involved or passages from lab safety standards. It shortens this into a few bullet points and the model tries again with this hint.
3. If the model is still not confident, the question and the hint are sent to a larger model (7B to 8B).
4. If that also fails, the system defers. It shows the user the options it was considering and the hint, and asks them to check with a safety officer or the safety data sheet.

## 4. Planned work

- **Checking the confidence scores.** The answer is read from the probabilities of the option letters. Models are known to prefer certain letters [2], and this reading can differ from what the model would actually write [3]. Before building on these scores we will shuffle the option order and compare with generated answers.
- **Choosing when to defer.** After temperature scaling [7], compare a fixed threshold, conformal prediction sets [4, 5], and a threshold chosen so that the error on answered questions stays below a target [6].
- **Using context only when needed.** Retrieval hurt when added to every question. We will test whether it helps when used only on the questions where the model is unsure.
- **Fine-tuning.** QLoRA [8] on a 1.5B or 3B model. One variant is trained with an extra "not sure" option, following R-Tuning [9]. We will check the effect on accuracy and on confidence, since fine-tuned models often become more overconfident.
- **Putting it together.** Run the full four-step system and compare with simpler ones: the small model alone, the large model alone, and retrieval on every question. For each, report how many questions were answered, how many were answered wrongly, and the compute cost.
- **Testing on real incidents (stretch goal).** The CAS Chemical Safety Library [10] is an open collection of real hazardous-reaction incidents. If the data can be obtained, we give the system the chemicals and conditions from each incident, without the outcome, and check whether it warns, says it is safe, or defers. Safe cases are added so that calling everything dangerous does not score well. If this does not work out, the 404 realistic scenarios in LabSafety Bench are used instead.

## 5. Evaluation

Accuracy overall and per hazard category, with confidence intervals. For confidence: calibration error before and after temperature scaling. For deferral: the fraction of questions answered at a fixed error level, and the fraction of all questions answered wrongly. On the realistic cases: hazards caught, hazards confidently missed, and false alarms.

## References

1. Y. Zhou et al. LabSafety Bench: Benchmarking LLMs on Safety Issues in Scientific Labs. Nature Machine Intelligence, 2026. arXiv:2410.14182.
2. C. Zheng et al. Large Language Models Are Not Robust Multiple Choice Selectors. ICLR, 2024. arXiv:2309.03882.
3. X. Wang et al. "My Answer is C": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models. Findings of ACL, 2024. arXiv:2402.14499.
4. A. N. Angelopoulos and S. Bates. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. 2021. arXiv:2107.07511.
5. B. Kumar et al. Conformal Prediction with Large Language Models for Multi-Choice Question Answering. 2023. arXiv:2305.18404.
6. Y. Geifman and R. El-Yaniv. Selective Classification for Deep Neural Networks. NeurIPS, 2017. arXiv:1705.08500.
7. C. Guo et al. On Calibration of Modern Neural Networks. ICML, 2017. arXiv:1706.04599.
8. T. Dettmers et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS, 2023. arXiv:2305.14314.
9. H. Zhang et al. R-Tuning: Instructing Large Language Models to Say "I Don't Know". NAACL, 2024. arXiv:2311.09677.
10. CAS Chemical Safety Library. https://safescience.cas.org/.
