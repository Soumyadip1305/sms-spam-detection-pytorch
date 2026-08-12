import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import torch 
from torch import nn


df=pd.read_csv("C:/Users/Soumyadip Saha/DeepLearning/56 Spam/sms+spam+collection/SMSSpamCollection",sep="\t", names=["type","message"])

df['spam']=df['type']=='spam'
df.drop('type',axis=1,inplace=True)

cv=CountVectorizer(max_features=1000)
messages=cv.fit_transform(df['message'])

x=torch.tensor(messages.todense(),dtype=torch.float32)
y=torch.tensor(df['spam'],dtype=torch.float32).reshape((-1,1))


print(x.shape)
print(y.shape)

# creating a model

model=nn.Linear(1000,1)
loss_fn=torch.nn.MSELoss()
optimizer=torch.optim.SGD(model.parameters(),lr=0.02)


for i in range(1,3000):
    # Training the model

    optimizer.zero_grad()
    outputs=model(x)
    loss=loss_fn(outputs,y)
    loss.backward()
    optimizer.step()

    if i%1000==0:
        print(loss)


model.eval()

with torch.no_grad():
    y_pred = (torch.sigmoid(model(x)) > 0.25).float()

accuracy = (y_pred == y).float().mean()

sensitivity = (y_pred[y == 1] == y[y == 1]).float().mean()

specificity = (y_pred[y == 0] == y[y == 0]).float().mean()

# Precision = TP / (TP + FP)
precision = (y_pred[y_pred == 1] == y[y_pred == 1]).float().mean()

print("Accuracy:", accuracy)
print("Sensitivity:", sensitivity)
print("Specificity:", specificity)
print("Precision:", precision)