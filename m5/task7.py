"""M5 - Task 7: Naive Bayes vs linear SVM on the reviews.
Run from the repo root:  python -m m5.task7"""
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

WHY = {
    "56a453a55f": "The reviewer says the food sounded great and mentions two good things, so NB, which adds up each word separately, counted words like great, good and nice as positive evidence and chose Bad, while the SVM gave more weight to gross, waste and never and chose the correct label Very bad.",
    "3318ac36f8": "The reviewer is shopping for an iPhone speaker and recalls a very bad past experience, so NB was pushed toward Very bad by words like phone, iphone, amazon and jobs, while the SVM focused on positive words like pleasantly, definitely and nice and chose Very good, which is closer to the true label Excellent.",
    "f99bdacfe9": "This reviewer loves the place and says the staff is friendly and the food is delicious, so NB treated words like love, hangout and staff as strong evidence for the top label Excellent, while the SVM also counted words such as but, move and really and settled one step lower on Very good.",
    "3b7fa0d52c": "The review is mixed because it calls the store standard fare but complains that parking can be atrocious, so NB was pushed to Bad by words like atrocious and walmart, while the SVM relied on milder words like standard, packed and bit and chose Very good.",
    "a1d76021d2": "This review has only two short sentences praising the martinis and the modern bar, so NB relied on topic words like martini, bar and modern to choose Very good, while the SVM gave weight to words like crazy, lounge and get and chose the higher label Excellent.",
}

d = pd.read_csv("reviews/reviews_labelled.csv")
train, test = train_test_split(d, test_size=0.2, random_state=42, stratify=d.rating_label)

cv = CountVectorizer(stop_words="english", min_df=3)
nb = MultinomialNB(alpha=0.5).fit(cv.fit_transform(train.text), train.rating_label)

tf = TfidfVectorizer(sublinear_tf=True, min_df=3)
svm = LinearSVC(C=0.3).fit(tf.fit_transform(train.text), train.rating_label)

test = test.copy()
test["nb_pred"] = nb.predict(cv.transform(test.text))
test["svm_pred"] = svm.predict(tf.transform(test.text))
acc_nb = float((test.nb_pred == test.rating_label).mean())
acc_svm = float((test.svm_pred == test.rating_label).mean())
dis = test[test.nb_pred != test.svm_pred]


def top_words(which, row, n=5):
    """words of this review that push the model toward ITS answer and away from the other model's answer"""
    if which == "nb":
        v, names = cv.transform([row.text]), cv.get_feature_names_out()
        a, b = list(nb.classes_).index(row.nb_pred), list(nb.classes_).index(row.svm_pred)
        diff = nb.feature_log_prob_[a] - nb.feature_log_prob_[b]
    else:
        v, names = tf.transform([row.text]), tf.get_feature_names_out()
        a, b = list(svm.classes_).index(row.svm_pred), list(svm.classes_).index(row.nb_pred)
        diff = svm.coef_[a] - svm.coef_[b]
    idx = v.nonzero()[1]
    return [w for _, w in sorted(((diff[i] * v[0, i], names[i]) for i in idx), reverse=True)[:n]]


def candidates(k=8):
    """first k disagreements, preferring different (nb_pred, svm_pred) pairs"""
    seen, out = set(), []
    for _, r in dis.iterrows():
        key = (r.nb_pred, r.svm_pred)
        if key not in seen:
            seen.add(key); out.append(r)
        if len(out) == k:
            break
    return out


def main():
    print(f"NB accuracy {acc_nb:.3f} | SVM accuracy {acc_svm:.3f} | disagreements {len(dis)} of {len(test)}\n")
    for r in candidates():
        print("review_id:", r.review_id, "| true:", r.rating_label, "| NB:", r.nb_pred, "| SVM:", r.svm_pred)
        print("TEXT:", r.text[:300].replace("\n", " "))
        print("  words pushing NB:", top_words("nb", r), "| words pushing SVM:", top_words("svm", r), "\n")
    rows = []
    for rid, why in WHY.items():
        r = test[test.review_id == rid]
        if len(r) == 0 or r.nb_pred.iloc[0] == r.svm_pred.iloc[0]:
            print("!! review", rid, "is not a disagreement - pick another"); continue
        if len(why.split()) < 8:
            print("!! the sentence for", rid, "needs at least 8 words"); continue
        rows.append({"review_id": rid, "nb_pred": r.nb_pred.iloc[0], "svm_pred": r.svm_pred.iloc[0], "why": why})
    print(len(rows), "valid explanations so far (need at least 5)")
    if len(rows) >= 5:
        json.dump(rows, open("m5/m5_task7.json", "w"), indent=2)
        print("saved m5/m5_task7.json")


if __name__ == "__main__":
    main()