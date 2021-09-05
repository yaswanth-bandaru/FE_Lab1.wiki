# Data Creation
```
##### importing libraries

from GoogleNews import GoogleNews
from newspaper import Article
from newspaper import Config
import pandas as pd
import nltk

##### configuring browser

user_agent = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_11_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/50.0.2661.102 Safari/537.36'
config = Config()
config.browser_user_agent = user_agent

##### searching the autonomous articles

googlenews=GoogleNews(start='01/01/2010',end='04/09/2021')
googlenews.search('Autonomous Cars')
result=googlenews.result()
df=pd.DataFrame(result)

##### fetching the articles 

for i in range(2,29):
    googlenews.getpage(i)
    result=googlenews.result()
    df=pd.DataFrame(result)

##### removing unavaialble articles
update_df = df.drop([42,112,187,200,228])

##### getting the full article and storing in excel
lst = []
for ind in update_df.index:
    d={}
    article = Article(update_df['link'][ind],config=config)
    article.download()
    article.parse()
    article.nlp()
    d['Date']=update_df['date'][ind]
    d['Media']=update_df['media'][ind]
    d['Title']=article.title
    d['Article']=article.text
    d['Summary']=article.summary
    lst.append(d)
news_df=pd.DataFrame(lst)
news_df.to_excel("articles.xlsx")

##### reading bbc dataset

df_bbc = pd.read_csv('Y:\\Masters_Content\\Feature_Engineering\\Lab1\\Data\\News_dataset.csv', sep=';')

##### creating autonomous category
news_df['Category'] = 'autonomous car'

##### extracting the required columns and creating a new dataframe
df_auto = news_df[['Article','Summary','Category']]
df_auto.rename(columns = {'Article':'File_Name','Summary':'Content'},inplace = True)

##### removing tech articles
df_bbc = df_bbc[df_bbc['Category'] != 'tech'].reset_index(drop = True)

##### concatenating bbc with autonomous articles
frames = [df_auto,df_bbc]
df_final_news = pd.DataFrame(pd.concat(frames,ignore_index = True))

##### saving the dataframe to csv
df_final_news = df_final_news.to_csv('Y:\\Masters_Content\\Feature_Engineering\\Lab1\\Data\dataset.csv')
```