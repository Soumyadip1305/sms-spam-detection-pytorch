import sys

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import torch
from torch import nn

df = pd.read_csv(
    "C:/Users/Soumyadip Saha/DeepLearning/56 Spam/sms+spam+collection/SMSSpamCollection",
    sep="\t",
    names=["type", "message"]
)

df["spam"] = df["type"] == "spam"
df.drop("type", axis=1, inplace=True)

# Take 80% training data
df_train = df.sample(frac=0.8, random_state=0)

df_val=df.drop(index=df_train.index)



# Convert text into numerical features
cv = CountVectorizer(max_features=5000)

messages_train= cv.fit_transform(df_train["message"])
messages_val=cv.transform(df_val['message'])

# Training:
# fit + transform

# Validation:
# only transform

x_train = torch.tensor(
    messages_train.todense(),
    dtype=torch.float32
)

y_val = torch.tensor(
    df_val["spam"].values,
    dtype=torch.float32
).reshape((-1, 1))

x_val = torch.tensor(
    messages_val.todense(),
    dtype=torch.float32
)

y_train = torch.tensor(
    df_train["spam"].values,
    dtype=torch.float32
).reshape((-1, 1))

# Creating a model
model = nn.Linear(5000, 1)

# Binary classification loss
loss_fn = nn.BCEWithLogitsLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.02
)


# Training the model
for i in range(0, 10000):

    optimizer.zero_grad()

    outputs = model(x_train)

    loss = loss_fn(outputs, y_train)

    loss.backward()

    optimizer.step()

    # if i % 1000 == 0:
    #     print(loss)


# Evaluation function
def evaluate_model(x, y):

    model.eval()

    with torch.no_grad():

        y_pred = (
            torch.sigmoid(model(x)) > 0.5
        ).float()

        accuracy = (y_pred == y).float().mean()

        sensitivity = (
            (y_pred[y == 1] == y[y == 1])
            .float()
            .mean()
        )

        specificity = (
            (y_pred[y == 0] == y[y == 0])
            .float()
            .mean()
        )

        precision = (
            (y_pred[y_pred == 1] == y[y_pred == 1])
            .float()
            .mean()
        )

        # print("Accuracy:", accuracy)
        # print("Sensitivity:", sensitivity)
        # print("Specificity:", specificity)
        # print("Precision:", precision)


# print("Evaluating on the Training Data:")
evaluate_model(x_train, y_train)

# print("Evaluating on the Validation Data:")
evaluate_model(x_val, y_val)


custom_messages=cv.transform([ # put in cntvect to convrt it in numrical data
    "We have release a new product, do you want to buy it?",
    "Winner! Great deal, call us to get this product for free",
    "Tomorrow is my birthday, do you come to the party?"
])  

x_custom=torch.tensor(custom_messages.todense(),dtype=torch.float32)

model.eval()

with torch.no_grad():
    pred = torch.sigmoid(model(x_custom))

for p in pred:
    probability = p.item()

    if probability > 0.5:
        print(f"Spam! Spam Probability: {probability:.2%}")
    else:
        print(f"Not Spam. Spam Probability: {probability:.2%}")