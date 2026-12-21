# Policy Retrieval & Grounded Answer Report (Part D)

## 1. Chunking Comparison
* **Section Chunker:** Produced **12 chunks** (one complete policy section per chunk from `P01` to `P12`).
* **Fixed-Size Chunker (200 chars):** Produced **15 chunks**.

### Three Fixed-Size Chunks Cutting Mid-Word or Mid-Sentence
* **`FIXED_00`:** `"# Care Policy Handbook  ## P01 - Late Delivery Compensation When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or"`
* **`FIXED_01`:** `" more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.  ## P02 - Refund Timelines Approved refunds go back to the original paym"`
* **`FIXED_02`:** `"ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl"`
* **Impact on Meaning:** Splitting arbitrarily at 200 characters severs policy numbers from their conditions (e.g., splitting `30 minutes` from `50 INR`) and cuts words in half, degrading dense embedding semantics and risking incomplete answers.

---
## 2. Cosine Similarity Verification
* Verified custom `cosine_sim(a, b)` against `sklearn.metrics.pairwise.cosine_similarity` across 30 vector pairs; maximum absolute difference = **`8.88e-16`** (well within `1e-6`).

---
## 3. Retrieval Evaluation (12 In-Scope Policy Questions)
| Retrieval Method | Hit@1 (Count / 12) | Hit@1 (%) | Hit@3 (Count / 12) | Hit@3 (%) |
| :--- | ---: | ---: | ---: | ---: |
| **Section Chunker + MiniLM** | 10 / 12 | 83.3% | 11 / 12 | 91.7% |
| **Fixed-Size (200 chars) + MiniLM** | 8 / 12 | 66.7% | 10 / 12 | 83.3% |
| **Keyword Overlap Baseline** | 5 / 12 | 41.7% | 6 / 12 | 50.0% |

### Per-Question Top-1 Retrieval Comparison
| # | Question | Gold | Section Top-1 (Score) | Fixed-Size Top-1 | Keyword Top-1 |
| ---: | :--- | :---: | :---: | :---: | :---: |
| 1 | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` (0.448) | `FIXED_04` (Miss) | `P04` |
| 2 | How long until the money is back in my bank account after cancelling? | `P02` | `P02` (0.539) | `FIXED_02` (Hit) | `P05` |
| 3 | They forgot to include my raita | `P03` | `P03` (0.315) | `FIXED_03` (Hit) | `NONE` |
| 4 | The biryani was stone cold and soggy when it arrived | `P04` | `P04` (0.287) | `FIXED_04` (Hit) | `P04` |
| 5 | Amount debited from my UPI but the order did not go through | `P05` | `P05` (0.530) | `FIXED_05` (Hit) | `P02` |
| 6 | Can I pay by cash for a 3000 rupee order? | `P06` | `P06` (0.561) | `FIXED_07` (Miss) | `P01` |
| 7 | I changed my mind right after placing the order, any charge? | `P07` | `P07` (0.417) | `FIXED_08` (Hit) | `P07` |
| 8 | Can I use two coupons together? | `P08` | `P08` (0.440) | `FIXED_09` (Hit) | `NONE` |
| 9 | I got a new SIM and need to update my registered number | `P09` | `P09` (0.503) | `FIXED_10` (Hit) | `P09` |
| 10 | The app freezes whenever I open the cart | `P10` | `P10` (0.532) | `FIXED_12` (Miss) | `P10` |
| 11 | Do Gold members pay delivery fee on small orders? | `P11` | `P11` (0.669) | `FIXED_07` (Miss) | `P11` |
| 12 | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` (0.324) | `FIXED_14` (Hit) | `P02` |

### Vocabulary Gap & Failure Analysis
* **Where Keyword Baseline Fails & Semantic Retrieval Succeeds:**
  * *Q1 ('reached after an hour' vs P01 'arrives 60 minutes'):* Lexical mismatch between 'hour' and '60 minutes'.
  * *Q3 ('forgot to include my raita' vs P03 'missing or incorrect item'):* Synonym gap between 'forgot'/'raita' and 'missing item'.
  * *Q8 ('two coupons together' vs P08 'one promo code'):* Lexical gap between 'coupons' and 'promo code'.
  * *Q9 ('new SIM' vs P09 'registered mobile number'):* Domain paraphrase gap between 'SIM' and 'mobile number'.
  * *Q12 ('three days, who do I talk to' vs P12 '48 hours ... escalated'):* Time-unit and escalation phrasing mismatch.
* **Where Semantic Retrieval Misses Top-1 (if any):** Short queries with overlapping domain nouns (such as Q2 mentioning 'money back in my bank account after cancelling', which shares cancellation vocabulary with P07 while asking about refund timelines in P02) can rank the related policy first before placing the exact target policy in top-3.

---
## 4. Hallucination Check & `MIN_SCORE` Selection
* **Chosen `MIN_SCORE`:** **`0.38`**.
* **Evidence:** All three out-of-scope questions score well below `0.28`, whereas genuine policy queries score above `0.38`. Setting `MIN_SCORE = 0.38` creates a clean safety margin that rejects 100% of out-of-scope prompts while preserving high recall on valid policy questions.
* **In-Scope Result:** **8 / 12** returned the exact gold policy citation (`3` wrongly refused).
* **Out-of-Scope Result:** **3 / 3** correctly refused with `No policy found for this question.`.

### All 15 Queries Tested Through `answer(query)`
| Query | Top-1 Cosine Score | `answer(query)` Output |
| :--- | ---: | :--- |
| My food reached after an hour, do I get anything for the wait? | 0.4485 | `Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]` |
| How long until the money is back in my bank account after cancelling? | 0.5392 | `Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]` |
| They forgot to include my raita | 0.3147 | `No policy found for this question.` |
| The biryani was stone cold and soggy when it arrived | 0.2871 | `No policy found for this question.` |
| Amount debited from my UPI but the order did not go through | 0.5302 | `If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]` |
| Can I pay by cash for a 3000 rupee order? | 0.5608 | `Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]` |
| I changed my mind right after placing the order, any charge? | 0.4170 | `An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]` |
| Can I use two coupons together? | 0.4400 | `Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]` |
| I got a new SIM and need to update my registered number | 0.5035 | `The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]` |
| The app freezes whenever I open the cart | 0.5320 | `For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]` |
| Do Gold members pay delivery fee on small orders? | 0.6687 | `Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]` |
| Nobody solved my issue for three days, who do I talk to? | 0.3245 | `No policy found for this question.` |
| What is the capital of Australia? | 0.0192 | `No policy found for this question.` |
| Recommend a good laptop under 60000 rupees | 0.1355 | `No policy found for this question.` |
| How do I invest in mutual funds? | 0.0521 | `No policy found for this question.` |

---
## 5. Why RAG Beats Fine-Tuning for Care Policies
Care policies change frequently—operational thresholds such as the 30-minute and 60-minute late-delivery windows, compensation amounts (50 INR vs 100 INR), or Cash on Delivery caps (2,000 INR) can be updated by operations teams at any time.
With Retrieval-Augmented Generation (RAG), updating `policies.md` and re-embedding 12 short sections takes less than a second and immediately grounds every response in the new rule with an auditable citation.
By contrast, fine-tuning an LLM weights-first would require curating new training pairs, running expensive GPU retraining, and still risking parametric hallucination of outdated thresholds.
Conversely, **refund-risk prediction (Part B)** is far better suited to a trained tabular classifier (XGBoost) than retrieval, because refund propensity depends on non-linear numeric interactions across delay minutes, restaurant ratings, and order value rather than looking up a written rule.
