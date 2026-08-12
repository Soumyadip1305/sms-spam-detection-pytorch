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
optimizer=torch.optim.SGD(model.parameters(),lr=0.01)


for i in range(1,10000):
    # Training the model

    optimizer.zero_grad()
    outputs=model(x)
    loss=loss_fn(outputs,y)
    loss.backward()
    optimizer.step()

    if i%100==0:
        print(loss)


model.eval()

with torch.no_grad():
    y_pred=model(x)
    print(y_pred)
    print(y_pred.min())
    print(y_pred.max())