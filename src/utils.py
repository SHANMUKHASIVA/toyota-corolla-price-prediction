import matplotlib.pyplot as plt


def draw_boxplot(df, col):

    plt.figure(
        figsize=(8, 3)
    )

    plt.boxplot(
        df[col],
        vert=False
    )

    plt.title(col)

    plt.show()


def save_csv(df):

    df.to_csv(
        "outputs/ToyotaCorolla_exported.csv",
        index=False
    )