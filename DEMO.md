# 5-minute live demo (for interviews)

## Before the interview (once, 2 minutes)
1. Open the `fraud-detection` folder in VS Code. In the terminal (type `deactivate` first if you see `(.venv)`), run:
   ```
   uvicorn api.main:app --reload
   ```
   Wait for `Application startup complete`.
2. In Chrome, open these tabs:
   - Your GitHub page: `github.com/akashrupnar/fraud-detection`
   - The API: `http://127.0.0.1:8000/docs`

## During the interview
**1. The problem (30 s), on the GitHub README**
"Banks must approve or block each card payment instantly. About 1 in 120 is fraud. A simple rule like 'flag anything over $200' misses most of it."

**2. The results (1 min), scroll the README**
- Headline table: 60% lower cost than the rule, 91% of fraud money caught.
- Chart "Rules only catch the obvious fraud": the rule catches 0% of hacked-terminal fraud; the model catches about 71%.

**3. Live demo (2 min), in the API tab**
Click **POST /score → Try it out**, paste each example, click **Execute**, and explain the answer.

**Example 1: normal purchase → APPROVE**
```json
{"transaction_id": 9000001, "customer_id": 15, "terminal_id": 5680, "amount": 28.0, "timestamp": "2018-08-29T10:00:00"}
```
Say: "Customer 15 usually spends about $27, so $28 is normal. Fraud probability is almost 0, so it's approved."

**Example 2: same card, unusually large amount → REVIEW**
```json
{"transaction_id": 9000002, "customer_id": 15, "terminal_id": 5680, "amount": 150.0, "timestamp": "2018-08-29T11:00:00"}
```
Say: "Same card, but $150 is about 5× its usual spend. The top reason shows `AMOUNT_VS_CUST_AVG_30D = 5.4`. That's the stolen-card pattern."

**Example 3: normal amount, but at a hacked terminal → REVIEW**
```json
{"transaction_id": 9000003, "customer_id": 15, "terminal_id": 5144, "amount": 30.0, "timestamp": "2018-08-29T12:00:00"}
```
Say: "Only $30, which a $200 rule would never catch. But this terminal's recent confirmed transactions were all fraud (`TERM_RISK_7D = 1.0`), so the model flags it. It only uses fraud labels older than 7 days, because banks confirm fraud late."

Also point at `latency_ms`: "Each decision takes a few milliseconds, including the web request."

**4. Engineering (1 min), back on GitHub**
- The green **tests** badge: 9 automated tests run on every push.
- "The live feature calculations exactly match the training ones. A test checks this, because training/serving skew is a common production bug."
- `models/lgbm_model.txt`: "saved as text, not pickle, so loading it can't run hidden code."

## If something goes wrong
- **API won't start:** run `pip install fastapi uvicorn`, then try again.
- **"data not found" or empty history:** run `python src/simulate.py` first.
- **Laptop problem:** the GitHub README alone tells the full story with charts. Walk through it.
- Restart the API before each demo (Ctrl + C, then run it again), so the examples give the same answers.
