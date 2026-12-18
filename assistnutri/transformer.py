import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

MODELE_DEFAUT = "cmarkea/distilcamembert-base"


def _lots_par_longueur(longueurs, taille_lot, melanger, graine):
    ordre = np.argsort(longueurs, kind="stable")
    lots = [ordre[i : i + taille_lot] for i in range(0, len(ordre), taille_lot)]
    if melanger:
        np.random.default_rng(graine).shuffle(lots)
    return lots


class ClassifieurTransformer:
    def __init__(
        self,
        modele=MODELE_DEFAUT,
        longueur_max=128,
        taille_lot=32,
        taux=5e-5,
        epoques=1,
        echauffement=0.06,
        fils=4,
        graine=0,
    ):
        self.nom_modele = modele
        self.longueur_max = longueur_max
        self.taille_lot = taille_lot
        self.taux = taux
        self.epoques = epoques
        self.echauffement = echauffement
        self.fils = fils
        self.graine = graine

    def _encoder(self, textes):
        return self.tokeniseur(
            list(textes), truncation=True, max_length=self.longueur_max, padding=False
        )["input_ids"]

    def _chargeur(self, identifiants, etiquettes, melanger, epoque):
        longueurs = np.array([len(i) for i in identifiants])
        lots = _lots_par_longueur(longueurs, self.taille_lot, melanger, self.graine + epoque)
        pad = self.tokeniseur.pad_token_id

        def assembler(indices):
            indices = indices[0]
            taille = max(len(identifiants[i]) for i in indices)
            entrees = torch.full((len(indices), taille), pad, dtype=torch.long)
            masque = torch.zeros((len(indices), taille), dtype=torch.long)
            for ligne, i in enumerate(indices):
                sequence = identifiants[i]
                entrees[ligne, : len(sequence)] = torch.tensor(sequence)
                masque[ligne, : len(sequence)] = 1
            sortie = {"input_ids": entrees, "attention_mask": masque, "indices": indices}
            if etiquettes is not None:
                sortie["labels"] = torch.tensor(etiquettes[indices], dtype=torch.long)
            return sortie

        return DataLoader(lots, batch_size=1, shuffle=False, collate_fn=assembler)

    def fit(self, textes, etiquettes, journal=None):
        torch.manual_seed(self.graine)
        torch.set_num_threads(self.fils)
        self.tokeniseur = AutoTokenizer.from_pretrained(self.nom_modele)
        self.modele = AutoModelForSequenceClassification.from_pretrained(
            self.nom_modele, num_labels=5
        )
        identifiants = self._encoder(textes)
        etiquettes = np.asarray(etiquettes)
        pas_par_epoque = math.ceil(len(identifiants) / self.taille_lot)
        total = pas_par_epoque * self.epoques
        optimiseur = torch.optim.AdamW(self.modele.parameters(), lr=self.taux, weight_decay=0.01)
        planning = get_linear_schedule_with_warmup(
            optimiseur, int(self.echauffement * total), total
        )
        self.historique = []
        self.modele.train()
        debut = time.time()
        pas = 0
        for epoque in range(self.epoques):
            cumul = 0.0
            for lot in self._chargeur(identifiants, etiquettes, True, epoque):
                lot.pop("indices")
                perte = self.modele(**lot).loss
                perte.backward()
                torch.nn.utils.clip_grad_norm_(self.modele.parameters(), 1.0)
                optimiseur.step()
                planning.step()
                optimiseur.zero_grad()
                pas += 1
                cumul += perte.item()
                if pas % 200 == 0:
                    point = {
                        "pas": pas,
                        "total": total,
                        "perte": cumul / 200,
                        "minutes": (time.time() - debut) / 60,
                    }
                    self.historique.append(point)
                    cumul = 0.0
                    if journal:
                        journal(point)
        self.duree_minutes = (time.time() - debut) / 60
        return self

    @torch.no_grad()
    def predict_proba(self, textes, taille_lot=128):
        torch.set_num_threads(self.fils)
        self.modele.eval()
        identifiants = self._encoder(textes)
        probabilites = np.zeros((len(identifiants), 5), dtype=np.float32)
        ancienne_taille = self.taille_lot
        self.taille_lot = taille_lot
        for lot in self._chargeur(identifiants, None, False, 0):
            indices = lot.pop("indices")
            logits = self.modele(**lot).logits
            probabilites[indices] = torch.softmax(logits, dim=-1).numpy()
        self.taille_lot = ancienne_taille
        return probabilites

    def predict(self, textes):
        return self.predict_proba(textes).argmax(axis=1)

    def sauver(self, dossier):
        dossier = Path(dossier)
        dossier.mkdir(parents=True, exist_ok=True)
        self.modele.save_pretrained(dossier)
        self.tokeniseur.save_pretrained(dossier)
        (dossier / "historique.json").write_text(json.dumps(self.historique, indent=1))
