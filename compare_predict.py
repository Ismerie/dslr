import sys
import pandas as pd

HOUSES = "Hogwarts House"


def load_csv(file):
    try:
        df = pd.read_csv(file)
    except FileNotFoundError:
        print(f"Erreur : le fichier '{file}' est introuvable.")
        sys.exit(1)
    except IsADirectoryError:
        print(f"Erreur : '{file}' est un dossier, pas un fichier CSV.")
        sys.exit(1)
    except PermissionError:
        print(f"Erreur : permission refusée pour lire '{file}'.")
        sys.exit(1)
    except pd.errors.EmptyDataError:
        print(f"Erreur : le fichier '{file}' est vide.")
        sys.exit(1)
    except Exception as e:
        print(f"Erreur inattendue lors de la lecture de '{file}' : {e}")
        sys.exit(1)

    missing = [col for col in [HOUSES] if col not in df.columns]
    if missing:
        print(f"Erreur : colonnes manquantes dans le csv : {', '.join(missing)}")
        sys.exit(1)

    return df


def compare_predict(df, df_bonus):
    same = df[HOUSES] == df_bonus[HOUSES]
    print(f"Accord entre les deux modèles : {same.mean() * 100:.2f}% ({same.sum()}/{len(same)} élèves)")
    print()
    print("Répartition des élèves pour le Batch Gradient Descent :")
    print(df[HOUSES].value_counts())
    print()
    print("Répartition des élèves pour le Stochastic Gradient Descent :")
    print(df_bonus[HOUSES].value_counts())


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 compare_predict.py <houses.csv> <houses_bonus.csv>")
        sys.exit(1)

    df = load_csv(sys.argv[1])
    df_bonus = load_csv(sys.argv[2])

    compare_predict(df, df_bonus)


if __name__ == "__main__":
    main()
