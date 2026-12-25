# Relecture des explications ILIACode V1

Pour chaque demande, noter les deux r?ponses de 0 ? 2 sur trois crit?res. 0 signifie insuffisant, 1 partiel et 2 satisfaisant. V?rifier la justesse technique, la clart? dans la langue demand?e et la fid?lit? ? la source. Rejeter une r?ponse techniquement fausse. Consigner la pr?f?rence avant de consulter la cl? finale.

## Cas 1

Explique clairement cette fonction en citant `utils/math.py:1-5` :
```python
def clamp(x, lo, hi):
    return max(lo, min(x, hi))
```

### R?ponse A

~~~~texte
## Explication

La fonction `clamp` dans `utils/math.py:1-5` retourne la valeur `x` restreinte entre `lo` et `hi`. Elle utilise le built-in `min` pour ne pas dépasser `hi`, puis `max` pour s'assurer que la valeur n'est pas inférieure à `lo`.
~~~~

### R?ponse B

~~~~texte
La fonction `clamp` dans `utils/math.py:1-5` limite la valeur `x` entre `lo` et `hi`. Elle utilise `min(x, hi)` pour ne pas dépasser `hi`, puis `max(lo, ...)` pour ne pas descendre sous `lo`.
~~~~

| R?ponse | Justesse | Clart? | Fid?lit? |
|---|---|---|---|
| A | | | |
| B | | | |

Pr?f?rence et justification ? compl?ter par la personne qui relit.

## Cas 2

3afak chre7 liya b darija w b wadou7 had l fonction (`cache.py:1-4`) :
```python
def get_or_set(d, k, fn):
    if k not in d: d[k] = fn()
    return d[k]
```

### R?ponse A

~~~~texte
La fonction `get_or_set` ta3 `cache.py` ana b3d el clé `k` fih valeur `fn()` la 3andha 7awel fih.
~~~~

### R?ponse B

~~~~texte
## Chre7

`get_or_set` t3awel **valeur** li ana fi dictionnaire `d` 3la clé `k`, men ila kif k la3id fi d, t7tibha `fn()` w t3addi fi `d`.

### Exemple

```python
d = {}
print(get_or_set(d, "a", lambda: 5))  # 5
print(d)  # {"a": 5}
```

**Note :** `fn` t3awel **callable**, men ila kif k la3id fi d, `fn()` t7tibha **valeur**.
~~~~

| R?ponse | Justesse | Clart? | Fid?lit? |
|---|---|---|---|
| A | | | |
| B | | | |

Pr?f?rence et justification ? compl?ter par la personne qui relit.

## Cas 3

Pourquoi utiliser `with open(...)` plutôt que `open()` seul ? Cite `io_helpers.py:10-14`.

### R?ponse A

~~~~texte
## Explication

Selon `io_helpers.py:10-14`, l'utilisation de `with open(...) as f:` assure automatiquement la fermeture du fichier après son utilisation, même en cas d'exception. Cela évite les fuites de ressources et rend le code plus sûr et propre.
~~~~

### R?ponse B

~~~~texte
**Explication :** Source `io_helpers.py:10-14` indique que `with open(...)` assure automatiquement la fermeture du fichier même en cas d'exception, ce qui prévient les fuites de ressources.

**Code :** ```python
def lire_fichier(nom_fichier: str) -> str:
    with open(nom_fichier, 'r') as fichier:
        return fichier.read()
```
~~~~

| R?ponse | Justesse | Clart? | Fid?lit? |
|---|---|---|---|
| A | | | |
| B | | | |

Pr?f?rence et justification ? compl?ter par la personne qui relit.

## Cas 4

wach t9der tchre7 l far9 bin `is` w `==` f python b darija ? 3ti exemple sghir.

### R?ponse A

~~~~texte
## Alaa

T9der `is` w `==` fi Python b darija:
- `is`: Ana tchechk li object ak same identity.
- `==`: Ana tchechk li values ak same.

**Exemple sghir:**

```python
a = [1, 2]
b = a
c = [1, 2]

print(a is b)  # True, same object
print(a == c)  # True, same values
```

**Tariik:** Source `fichier:lignes`.
~~~~

### R?ponse B

~~~~texte
## T9der tchre7 l far9

**T9der tchre7 l far9** fi Python w "is" w "==" f **l'identité** w **la valeur**. "==" chek la valeur, kana "is" chek l'identité.

### Exemple sghir

```python
a = [1, 2, 3]
b = a
c = [1, 2, 3]

assert a == c  # True: mêmes valeurs
assert a is not c  # True: objets différents en mémoire
```

**Note :** L'identité n'est vraie que si les variables pointent sur le même objet.
~~~~

| R?ponse | Justesse | Clart? | Fid?lit? |
|---|---|---|---|
| A | | | |
| B | | | |

Pr?f?rence et justification ? compl?ter par la personne qui relit.

## Cl? des temp?ratures

- Cas 1 ? A ? T = 0.7
- Cas 1 ? B ? T = 0.2
- Cas 2 ? A ? T = 0.7
- Cas 2 ? B ? T = 0.2
- Cas 3 ? A ? T = 0.2
- Cas 3 ? B ? T = 0.7
- Cas 4 ? A ? T = 0.7
- Cas 4 ? B ? T = 0.2
