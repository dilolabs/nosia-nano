# Nosia Nano — pièces jointes en entrée

Objectif : permettre à OpenCode et aux clients de l’API de poser des questions
sur des images avec le modèle NemoChonk déjà installé sur le DGX Spark. Le
traitement reste local. La réponse reste textuelle, avec les mêmes possibilités
de streaming, de sortie structurée et d’appels d’outils.

## Contrat

- Accepter dans les messages `user` de `/v1/chat/completions` des parties
  `{"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}` et dans
  `/v1/responses` des parties `{"type":"input_image","image_url":"data:image/png;base64,…"}`.
  Conserver l’ordre du texte et des images sur plusieurs tours. Accepter le
  détail absent ou `auto`. Refuser explicitement les autres niveaux.
- Accepter de une à quatre images fixes PNG, JPEG ou WebP par requête.
  Conserver le plafond HTTP de 16 Mio, base64 inclus. Vérifier format réel,
  dimensions et allocation avant décompression : au plus 16 mégapixels par
  image, 32 mégapixels cumulés, 16 384 pixels par côté. Borner également la
  mémoire de décodage simultanée et celle des images en file d’attente.
- Refuser URL distantes, chemins, fichiers, animations, types incohérents et
  images invalides par une erreur HTTP 400 avant la génération. Ne jamais
  écrire de données d’image dans les journaux, les erreurs ou sur disque.
- Les routes de tokenisation comptent et retournent les marqueurs visuels
  d’un message. Ces identifiants seuls ne transportent aucune image.
  `/v1/completions`, la CLI et le mode batch gardent leur fonctionnement texte.
  L’exemple OpenCode 512K annonce `text` et `image` en entrée.

## Traitement et mémoire

Rust décode les pièces jointes, compose la transparence sur fond blanc,
redimensionne et normalise selon `mistral_common` et `tekken.json`. Le grand
côté est limité à 1 540 pixels, la grille est arrondie au multiple de 28
supérieur. Les marqueurs `[IMG]`, `[IMG_BREAK]` et `[IMG_END]` occupent au plus
3 080 positions par image. Ils comptent dans le contexte, les quotas et l’usage.

Le moteur valide et charge à la première demande visuelle les 276 tenseurs
BF16 du checkpoint (3,11 Gio). L’encodeur CUDA applique les 30 couches de
vision, la fusion des zones 2 × 2 et la projection vers les 3 072 dimensions
du modèle de langage. Le préremplissage injecte ces vecteurs aux seules
positions `[IMG]` associées aux pièces jointes, y compris au passage d’une
frontière de bloc et dans le chemin MTP. Le décodage texte reste inchangé.

Traiter les images en série sur le thread du moteur avec mémoire temporaire
bornée, sans matrice d’attention complète pour l’image maximale. Documenter
le supplément de mémoire, vérifier la capacité avant allocation et renvoyer
une erreur explicite en cas de ressources insuffisantes. Libérer les données
des requêtes terminées ou annulées. Une erreur de vision ne doit pas empêcher
une requête texte ultérieure. Conserver les profils 270K × 8 et 512K × 4.

Pour cette première version, exclure les requêtes avec images de la reprise
et de la publication de préfixes. Deux images de même taille produisent les
mêmes marqueurs : comparer ces marqueurs seuls ferait réutiliser des pixels
erronés. Le cache des requêtes texte garde ses règles existantes.

## Validation et exploitation

- Tester les formats, les limites, le mélange texte/image, la tokenisation,
  les erreurs, les annulations et l’isolation du cache, y compris entre deux
  clients et avec des marqueurs bruts. Vérifier la régression texte.
- Comparer des valeurs intermédiaires et la projection visuelle à une
  référence indépendante sur des entrées déterministes. Vérifier le traitement
  de deux images de mêmes dimensions et de contenus distincts, l’ordre de deux
  pièces jointes et une image qui traverse la frontière de 2 048 tokens.
- Valider en inférence les deux API, les flux SSE, le JSON, les outils et une
  pièce jointe OpenCode. Mesurer la mémoire et le coût de la première image.
  Décrire les contrôles réellement exécutés et les limites restantes.
- Développer sur `nano-vision` à partir de `v9.0.0`. Préserver le service
  courant, le port, la clé, les archives et les réglages de l’autre machine.
  Si la qualification complète nécessite de libérer le GPU, prévoir une
  fenêtre autorisée sans client ni benchmark, avec restauration de la V9.
  Après validation, basculer le service 512K sur la nouvelle image, vérifier
  les deux adresses et OpenCode, et conserver la V9 en repli. Aucun changement
  de `main` ni publication distante.
