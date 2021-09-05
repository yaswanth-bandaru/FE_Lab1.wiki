# Data Creation

`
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
`
# EDA

`
##### importing libraries

import pandas as pd
import matplotlib.pyplot as plt
import pickle
import seaborn as sns
sns.set_style("whitegrid")
import altair as alt

##### Code for hiding warnings
import warnings
warnings.filterwarnings("ignore")

# loading dataset

df_path = "Y:/Masters_Content/Feature_Engineering/Lab1/Data/"
df_path2 = df_path + 'dataset.csv'
df = pd.read_csv(df_path2)

##### Number of articles in each category

bars = alt.Chart(df).mark_bar(size=50).encode(
    x=alt.X("Category"),
    y=alt.Y("count():Q", axis=alt.Axis(title='Number of articles')),
    tooltip=[alt.Tooltip('count()', title='Number of articles'), 'Category'],
    color='Category'

)

text = bars.mark_text(
    align='center',
    baseline='bottom',
).encode(
    text='count()'
)

(bars + text).interactive().properties(
    height=300, 
    width=700,
    title = "Number of articles in each category",
)
`
![artcles_number](https://user-images.githubusercontent.com/30667531/132132345-65c92a31-371a-4705-b5eb-ceef2970e87c.png)

`
##### % of articles in each category

df['id'] = 1
df2 = pd.DataFrame(df.groupby('Category').count()['id']).reset_index()

bars = alt.Chart(df2).mark_bar(size=50).encode(
    x=alt.X('Category'),
    y=alt.Y('PercentOfTotal:Q', axis=alt.Axis(format='.0%', title='% of Articles')),
    color='Category'
).transform_window(
    TotalArticles='sum(id)',
    frame=[None, None]
).transform_calculate(
    PercentOfTotal="datum.id / datum.TotalArticles"
)

text = bars.mark_text(
    align='center',
    baseline='bottom',
    #dx=5  # Nudges text to right so it doesn't appear on top of the bar
).encode(
    text=alt.Text('PercentOfTotal:Q', format='.1%')
)

(bars + text).interactive().properties(
    height=300, 
    width=700,
    title = "% of articles in each category",
)
`
![artcles_percent](https://user-images.githubusercontent.com/30667531/132132348-b0ef24f6-8fe2-472c-a08a-7e2b5405ac4f.png)

`
##### News length by category

df['News_length'] = df['Content'].str.len()
plt.figure(figsize=(12.8,6))
sns.distplot(df['News_length']).set_title('News length distribution');
`
![art_length](https://user-images.githubusercontent.com/30667531/132132351-98624dce-08c1-40c6-83d5-c6f2c53b7062.png)

`
##### Let's remove from the 95% percentile onwards to better appreciate the histogram:

quantile_95 = df['News_length'].quantile(0.95)
df_95 = df[df['News_length'] < quantile_95]
plt.figure(figsize=(12.8,6))
sns.distplot(df_95['News_length']).set_title('News length distribution');
`
![art_length_dist](https://user-images.githubusercontent.com/30667531/132132354-da816ef0-b773-4046-8005-d8a20eef1350.png)

`
##### Let's now plot a boxplot:

plt.figure(figsize=(12.8,6))
sns.boxplot(data=df_95, x='Category', y='News_length');
`
![box_plot](https://user-images.githubusercontent.com/30667531/132132355-73e4743c-4eb5-4e16-a72c-54a4d33c119c.png)

`
##### We'll save the dataset:
with open('News_dataset.pickle', 'wb') as output:
    pickle.dump(df, output)
`


