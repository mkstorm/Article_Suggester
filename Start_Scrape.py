#!/usr/bin/env python3
import json
import requests
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string
from gensim.models.doc2vec import TaggedDocument
import gensim
from scipy import spatial
import statistics

#This is based on A tokenized json file with articles which are rated 1-2, in this format.
#{"id": 1, "text": ["danmark", "seneste", "tid", "vanskeligt", "skaffe", "hækkerup"], "annotations": [{"label": 1, "user": 1}], "meta": {}, "annotation_approver": null}
#Where 'Label' is the rating

#Parse News Site
URL = 'https://www.dr.dk/nyheder/seneste'
r = requests.get(URL)
soup = BeautifulSoup(r.content, 'html.parser')

#Crawling and Getting Links of Articles
print("Starting Crawl in: https://www.dr.dk/nyheder/seneste")
links = []
for link in soup.find_all('a', href=True):
    if str(link['href']).startswith('/nyheder/seneste'):
        #print(link['href'])
        links.append("https://www.dr.dk"+str(link['href']))

#Search Article Links for Titles And Body Text
print("Getting Article Parts")
title_article = []
body = []
link_list = []
for i in range(len(links)):
    body_text = ""
    response = requests.get(links[i])
    soup_next= BeautifulSoup(response.content, 'html.parser')
    title_article.append(soup_next.title.text.strip())
    link_list.append(links[i])
    body.append(soup_next.get_text())

#Remove Duplicates in our Lists
print("Removing Duplicates")
title_article = list(dict.fromkeys(title_article))
body = list(dict.fromkeys(body))
link_list = list(dict.fromkeys(link_list))
print(f"Articles Found: {len(title_article)}")

#Using Nlt To remove Stopwords and Make a list of Words [Test, Great, Method]
print("Removing stopwords/tokenize")
nltk.download('stopwords')
nltk.download('punkt_tab')
stop_words = set(stopwords.words('danish'))
for i in range(len(body)):
    out = body[i].translate(str.maketrans('','', string.punctuation))
    word_tokens = word_tokenize(out.lower())
    filtered_sentence = [w for w in word_tokens if not w in stop_words]
    body[i] = filtered_sentence

#Load Tokenized Training set. Convert to a tagged format For ML model
print("Tagging")
data=[]
tagged_data = []
with open('Rated_articles_Tokenized.jsonl') as json_file:
    for line in json_file.readlines():
        data.append(json.loads(line))

for i in range(len(data)):
    tags = TaggedDocument(data[i]['text'],[i])
    tagged_data.append(tags)

#Train Doc2Vec ML model (Numerical Representation of Articles)
print("Creating model")
model = gensim.models.doc2vec.Doc2Vec(vector_size=50, min_count=2, epochs=40)
model.build_vocab(tagged_data)
model.train(tagged_data, total_examples=model.corpus_count, epochs=model.epochs)

#Cosine Distance Relation so spatial.distance smaller = more similar.
#Average annotation, Similar trained articles, if their average is high enough, new article is accepted.
print("checking article similarity against training set and if its worth reading")
accepted_list = []
article_id = []
for j in range(len(body)):
    vector = model.infer_vector(body[j])

    for i in range(len(data)):
        vector1 = model.infer_vector(data[i]['text'])
        similairty = spatial.distance.cosine(vector, vector1)
        #print("Similarity", similairty, sep=": ")
        if similairty <= 0.525:
            article_id.append(data[i]['id'])

    annotation_list = []
    for r in range(len(article_id)):
        for t in range(len(data)):
            if article_id[r] == data[t]['id']:
                annotation_list.append(data[t]['annotations'][0]['label'])
            else:
                continue

    if len(annotation_list) > 0:
        average_annotation = statistics.mean(annotation_list)
        #print("Average Annotation", average_annotation, sep=": ")
    else:
        average_annotation = 0

    if average_annotation >= 1.5:
        accepted_list.append(title_article[j])

        data_out = {
            "link": link_list[j],
            "title": title_article[j]
        }

        with open('Accepted_Articles.json', 'a') as outfile:
            json.dump(data_out, outfile, indent=2)

print(f"Similar articles: {len(article_id)}")
print(f"Articles confirmed: {len(accepted_list)}")
