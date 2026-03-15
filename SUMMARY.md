# Zerve Hackathon: Which User Behaviors Predict Long-Term Success?

## Written Summary

**Author:** Sibaram  
**Dataset:** Zerve Product Analytics (Sep–Dec 2025)  
**Analysis:** [zerve_user_success_analysis.ipynb](zerve_user_success_analysis.ipynb)

---

## The Question

> "Which user behaviors and workflows are most predictive of long-term success?"

We operationalized this into a concrete, data-driven question: **Can we predict, from a user's first 7 days on Zerve, whether they will become a long-term successful user — and which specific behaviors during that window matter most?**

---

## How We Defined Success

Long-term success isn't a single metric. We defined it as a composite of three dimensions that together capture genuine, sustained value realization:

| Dimension | Criterion | Rationale |
|-----------|-----------|-----------|
| **Retention** | Active in ≥ 3 distinct calendar weeks | Proves the user didn't churn after initial curiosity |
| **Productive Depth** | ≥ 5 block runs or agent tool calls | Demonstrates real workflow execution, not passive browsing |
| **Return Behavior** | At least 1 sign-in after their first week | Confirms deliberate re-engagement |

**Result:** 98 of 5,407 users (1.8%) qualified as "successful." This low rate is typical for PLG SaaS products and makes prediction challenging but valuable — identifying these users early enables targeted retention and expansion strategies.

---

## Methodology

### 1. Exploratory Data Analysis
- Analyzed 408,919 events across 141 event types from 5,407 users over 3 months
- Categorized events into behavioral groups: agent interaction, block management, credits, onboarding, canvas, fullscreen, deployment, authentication, and file operations
- Produced activity heatmaps, user distribution analyses, and daily trend visualizations

### 2. Feature Engineering (First-Week Prediction)
We engineered **36 behavioral features** exclusively from each user's first 7 days, simulating a real-world early-warning system. Feature categories:

- **Volume metrics**: Total events, active days, active hours, sessions
- **Behavioral category counts**: Agent interactions, block operations, credit usage, etc.
- **Specific high-value actions**: Block creation, block execution, agent chat, onboarding completion
- **Agent sophistication**: Tool call diversity, total tool calls
- **Temporal patterns**: Day-1 activity intensity, first-week span
- **Engagement signals**: Onboarding completion vs. skip, credit limit hits

### 3. Behavioral Segmentation (K-Means Clustering)
- Applied K-Means clustering (k=4) on standardized behavioral features
- Visualized segments using PCA projection
- Identified four natural user archetypes with distinct success rates

### 4. Predictive Modeling
Three complementary models with stratified 5-fold cross-validation:

| Model | ROC-AUC | Avg Precision | F1 Score | Strength |
|-------|---------|---------------|----------|----------|
| **Random Forest** | **0.920** | **0.402** | **0.442** | Best overall performance |
| **XGBoost** | 0.899 | 0.386 | 0.332 | Feature importance + SHAP |
| **Logistic Regression** | 0.847 | 0.252 | 0.207 | Interpretable coefficients |

All models used class balancing (weighted loss / scale_pos_weight) to handle the 1.8% positive rate.

### 5. Model Interpretability
- **SHAP values** from XGBoost for global and per-feature impact
- **Logistic regression coefficients** for directional odds ratios
- **SHAP dependence plots** for top features showing non-linear thresholds

### 6. Survival Analysis
- **Kaplan-Meier curves** segmented by agent usage, onboarding completion, Day-1 intensity, and block creation
- **Cox Proportional Hazards model** for hazard ratios of behavioral predictors

---

## Key Findings

### Finding 1: Consistency Beats Intensity
Users active on **3+ days in their first week** are dramatically more likely to succeed than those who had a single high-intensity session. This emerged as the #1 predictor across all models. Zerve should optimize for "come-back-tomorrow" rather than "do-everything-today."

### Finding 2: Agent Adoption Is the Strongest Differentiator
Users who engaged with Zerve's AI agent capabilities (tool calls, chat, prompt-based workflows) in their first week had vastly higher success rates. Agent tool call diversity — using multiple different agent tools, not just one — was especially predictive. This suggests the agent is Zerve's core differentiating value.

### Finding 3: Block Creation → Execution Is the Critical Funnel
The "Created a Block → Ran a Block" conversion is the make-or-break moment. Users who reached the "run" stage were far more likely to succeed. Many users explore the UI but never complete the creation-execution loop.

### Finding 4: Onboarding Completion Matters More Than Expected
Users who completed onboarding (rather than skipping it) showed meaningfully higher success rates. The onboarding likely teaches critical workflows that users wouldn't discover on their own.

### Finding 5: Four Distinct User Archetypes
| Segment | Description | Success Rate |
|---------|-------------|-------------|
| Power Users (Agent-Heavy) | Heavy agent usage, broad feature adoption | Highest |
| Engaged Builders | Focused on block creation/execution workflows | High |
| Explorers | Browse features but take fewer productive actions | Moderate |
| Drive-by Visitors | Minimal engagement after sign-up | Lowest |

### Finding 6: Credit Exhaustion Is a Positive Signal
Users who hit their credit limit in the first week were *more* likely to become long-term successful users, not less. This counterintuitive finding suggests credit limits signal genuine usage demand — these users are upgrade candidates, not churn risks.

---

## Actionable Recommendations

1. **First 3 Days Are Critical**: Implement guided tutorials that lead users to create and run at least one block within 72 hours. This is the highest-leverage intervention.

2. **Surface Agent Capabilities in Onboarding**: Since agent usage is the strongest differentiator, make it a core part of the first-run experience. Show users what the agent can do with a template prompt.

3. **Reduce Onboarding Skip Rate**: Consider making onboarding shorter but harder to skip. Users who complete it succeed at higher rates.

4. **Build an Early Warning System**: With a ROC-AUC of 0.92, the Random Forest model can flag at-risk users by Day 7. Users predicted as non-successful should receive targeted nudges (email, in-app).

5. **Credit Limit Users Are Upgrade Candidates**: Don't treat credit exhaustion as a negative signal. These users have proven demand — route them to upgrade paths, not just "try again later" messages.

6. **Feature Discovery Drives Commitment**: Users who explore more event types (higher feature breadth) are more successful. Consider progressive feature disclosure or "did you know?" prompts.

---

## Tools & Technologies

- **Python**: pandas, numpy, scikit-learn, XGBoost, SHAP, lifelines, matplotlib, seaborn, plotly
- **Analysis Platform**: Zerve (notebook + agent capabilities)
- **Statistical Methods**: K-Means clustering, PCA, Logistic Regression, Random Forest, XGBoost, SHAP, Kaplan-Meier survival analysis, Cox Proportional Hazards
