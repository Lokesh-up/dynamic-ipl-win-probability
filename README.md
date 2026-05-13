Create a complete B.Tech-level machine learning project titled “Dynamic IPL Win Probability Prediction using MLP and Comparative ML Models”.

The project should predict the win probability of the batting team during the second innings of an IPL match. Use MLP as the main model and compare it with Perceptron, Logistic Regression, and Random Forest.

Use Python, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib, and Streamlit.

Project requirements:

1. Dataset:
- Use an IPL dataset named IPL.csv inside a data/ folder.
- Use only second innings data.
- Important columns include innings, batting_team, bowling_team, city, runs_target, team_runs, team_balls, team_wicket, and match_won_by.

2. Feature engineering:
Create the following features:
- target = runs_target
- current_score = team_runs
- runs_left = target - current_score
- balls_left = 120 - team_balls
- wickets_left = 10 - team_wicket
- current_run_rate = current_score * 6 / team_balls
- required_run_rate = runs_left * 6 / balls_left
- result = 1 if batting_team == match_won_by else 0

3. Data leakage handling:
Remove completed or already decided match states:
- Keep only rows where runs_left > 0
- Keep only rows where wickets_left > 0
- Keep only rows where balls_left > 0
- Keep only rows where team_balls > 0

4. Input features:
Use these features for training:
- batting_team
- bowling_team
- city
- target
- runs_left
- balls_left
- wickets_left
- current_run_rate
- required_run_rate

Target variable:
- result

5. Models:
Train and compare:
- Perceptron
- Logistic Regression
- Random Forest
- Multi-Layer Perceptron

Use MLP as the main model. MLP should use hidden layers like (64, 32), ReLU activation, Adam optimizer, max_iter around 300, and random_state=42.

6. Preprocessing:
Use a Scikit-learn Pipeline.
- OneHotEncode categorical columns: batting_team, bowling_team, city
- Scale numerical columns: target, runs_left, balls_left, wickets_left, current_run_rate, required_run_rate
- Use ColumnTransformer.

7. Train-test split:
Use 80-20 split with random_state=42 and stratify=y.

8. Evaluation:
Evaluate all models using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- Log Loss

Generate and save:
- MLP confusion matrix
- Model accuracy comparison graph
- ROC curve comparison graph
- Log loss comparison graph
- Model comparison CSV

9. Prediction:
Create a predict.py file that loads the trained MLP model and predicts:
- batting team win probability
- bowling team win probability

The prediction input should include:
- batting_team
- bowling_team
- city
- target
- current_score
- completed_overs
- balls_completed_in_current_over
- wickets_lost

Handle cricket overs correctly:
- Do not use decimal overs like 15.8 or 15.9.
- Use completed_overs and balls_completed_in_current_over separately.
- balls_used = completed_overs * 6 + balls_completed_in_current_over

Calculate:
- runs_left
- balls_left
- wickets_left
- current_run_rate
- required_run_rate

10. Streamlit app:
Create app.py with two pages:
- Predict Win Probability
- Model Evaluation

Predict page should include:
- Batting team dropdown
- Bowling team dropdown
- City dropdown
- Target score input
- Current score input
- Completed overs input
- Balls completed in current over input
- Wickets lost input
- Predict button
- Batting team win probability
- Bowling team win probability
- Calculated match features table
- Probability bar chart

Model Evaluation page should show:
- Model comparison table
- MLP confusion matrix
- Accuracy comparison graph
- ROC curve comparison graph
- Log loss comparison graph

11. Input validation:
Add validation for:
- batting team and bowling team cannot be same
- target must be greater than 0
- current score cannot be negative
- wickets lost must be between 0 and 9
- completed overs must be between 0 and 19
- balls completed in current over must be between 0 and 5
- current score cannot be greater than target
- at least one ball must be completed
- innings must be less than 20 overs

12. File structure:
Create this structure:

ipl-win-probability-mlp/
│
├── data/
│   └── IPL.csv
│
├── models/
│
├── outputs/
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── predict.py
│   └── utils.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore

13. README:
Create a professional README explaining:
- project objective
- why second innings is used
- features used
- models used
- MLP explanation
- evaluation metrics
- how to run the project
- limitations
- future enhancements

14. Important:
Make the code clean, beginner-friendly, well-commented, and suitable for a B.Tech machine learning course project. The final project should be resume-worthy and easy to explain in viva.