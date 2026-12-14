"""Lecture d'une partition via un pool de 10 threads ('10 doigts').

Dépendances :
    Les dépendances de piano_pitch.py (numpy, librosa, soundfile)
    Optionnel pour l'écoute temps réel : pip install sounddevice

Exemples :
    python piano_threads.py Grand_Piano_E4.wav partition.json
    python piano_threads.py Grand_Piano_E4.wav partition.json --sortie rendu.wav
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import heapq
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import soundfile as sf

from .piano_pitch import lire_note, detecter_frequence, ajuster_duree, changer_note

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None

MAX_DOIGTS = 10


@dataclass(order=True)
class EvenementNote:
    """Événement musical trié par instant de déclenchement (secondes)."""

    instant_s: float
    ordre: int
    note: str = field(compare=False)
    duree_s: float = field(compare=False)
    vel: float = field(compare=False, default=0.8)
    doigt_assigne: int | None = field(compare=False, default=None)


class DoigtWorker(threading.Thread):
    """Thread représentant un doigt (1 parmi 10) qui attend et joue des notes."""

    def __init__(
        self,
        doigt_id: int,
        orchestrateur: "LecteurPartitionThreads",
    ) -> None:
        super().__init__(name=f"Doigt-{doigt_id:02d}", daemon=True)
        self.doigt_id = doigt_id
        self.orch = orchestrateur
        self.notes_jouees = 0

    def run(self) -> None:
        while True:
            event = self.orch.recuperer_prochain_evenement()
            if event is None:
                return

            # Attend l'instant exact d'apparition de la note
            maintenant = time.monotonic() - self.orch.t0
            attente = event.instant_s - maintenant
            if attente > 0:
                self.orch.attendre_delai(attente)
                if self.orch.est_arrete():
                    return

            if self.orch.est_arrete():
                return

            self.orch.jouer_note(event, doigt_id=self.doigt_id)
            self.notes_jouees += 1


class LecteurPartitionThreads:
    """Coordonne 10 threads pour jouer une partition sur un échantillon de piano."""

    def __init__(
        self,
        fichier_piano: str | Path,
        sr_cible: int | None = None,
        note_source: str | None = None,
        garder_duree: bool = False,
        fichier_sortie: str | Path | None = None,
        verbose: bool = True,
    ) -> None:
        self.fichier_piano = Path(fichier_piano)
        self.note_source = note_source
        self.garder_duree = garder_duree
        self.fichier_sortie = Path(fichier_sortie) if fichier_sortie else None
        self.verbose = verbose

        # Charge le son source une fois
        donnees, sr = sf.read(self.fichier_piano, dtype="float32", always_2d=True)
        self.sr = sr_cible or sr
        signal = donnees.T  # (canaux, échantillons)
        if sr_cible and sr_cible != sr:
            import librosa

            signal = librosa.resample(
                signal, orig_sr=sr, target_sr=sr_cible, res_type="soxr_hq"
            )

        self.signal_base = signal
        self.canaux = signal.shape[0]
        self.midi_source = self._determiner_midi_source(signal, self.sr)

        # Cache protégé par verrou pour les notes déjà préparées
        self._cache_lock = threading.Lock()
        self._cache_notes: dict[tuple[int, int, bool], np.ndarray] = {}

        # File prioritaire d'événements protégée par Condition
        self._cond = threading.Condition()
        self._file_evenements: list[EvenementNote] = []
        self._fin_partition = False
        self._stop = False
        self.t0 = 0.0

        # Buffer d'enregistrement si export WAV demandé
        self._buffer_lock = threading.Lock()
        self._pistes_rendues: list[tuple[int, np.ndarray]] = []
        self._duree_totale_s = 0.0

        # 10 threads ("10 doigts")
        self.doigts: list[DoigtWorker] = [
            DoigtWorker(i + 1, self) for i in range(MAX_DOIGTS)
        ]

    def _determiner_midi_source(self, signal: np.ndarray, sr: int) -> float:
        if self.note_source is None:
            freq = detecter_frequence(signal, sr)
            return float(__import__("librosa").hz_to_midi(freq))
        classe, octave = lire_note(self.note_source)
        if octave is None:
            raise ValueError("note_source doit préciser l'octave, ex. 'E4'.")
        return float(12 * (octave + 1) + classe)

    def _resoudre_midi_cible(self, note: str) -> int:
        classe, octave = lire_note(note)
        if octave is None:
            return int(classe + 12 * round((self.midi_source - classe) / 12))
        return int(12 * (octave + 1) + classe)

    def preparer_onde_note(
        self, note: str, duree_s: float, vel: float = 0.8
    ) -> np.ndarray:
        """Génère (ou lit dans le cache) l'onde audio d'une note à une durée donnée."""
        midi_cible = self._resoudre_midi_cible(note)
        # Quantification légère de la durée (au centième de seconde) pour favoriser le cache
        duree_cle = max(1, round(duree_s * 100))
        cle = (midi_cible, duree_cle, self.garder_duree)

        with self._cache_lock:
            onde = self._cache_notes.get(cle)
            if onde is None:
                ecart = midi_cible - self.midi_source
                ratio = 2 ** (ecart / 12)
                if self.garder_duree:
                    import librosa

                    onde = librosa.effects.pitch_shift(
                        self.signal_base,
                        sr=self.sr,
                        n_steps=ecart,
                        res_type="soxr_hq",
                    )
                else:
                    import librosa

                    onde = librosa.resample(
                        self.signal_base,
                        orig_sr=self.sr * ratio,
                        target_sr=self.sr,
                        res_type="soxr_hq",
                    )
                onde = ajuster_duree(onde, self.sr, duree_cle / 100.0).astype(
                    np.float32
                )
                self._cache_notes[cle] = onde

        gain = float(np.clip(vel, 0.0, 1.5))
        return onde * gain

    def soumettre_evenement(self, event: EvenementNote) -> None:
        with self._cond:
            heapq.heappush(self._file_evenements, event)
            self._cond.notify()

    def marquer_fin_partition(self) -> None:
        with self._cond:
            self._fin_partition = True
            self._cond.notify_all()

    def est_arrete(self) -> bool:
        with self._cond:
            return self._stop

    def arreter(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def attendre_delai(self, secondes: float) -> None:
        with self._cond:
            fin = time.monotonic() + secondes
            while not self._stop:
                reste = fin - time.monotonic()
                if reste <= 0:
                    break
                self._cond.wait(timeout=min(reste, 0.05))

    def recuperer_prochain_evenement(self) -> EvenementNote | None:
        with self._cond:
            while (
                not self._file_evenements and not self._fin_partition and not self._stop
            ):
                self._cond.wait(timeout=0.1)
            if self._stop:
                return None
            if self._file_evenements:
                return heapq.heappop(self._file_evenements)
            if self._fin_partition:
                return None
            return None

    def jouer_note(self, event: EvenementNote, doigt_id: int) -> None:
        onde = self.preparer_onde_note(event.note, event.duree_s, event.vel)

        if self.verbose:
            print(
                f"[t={event.instant_s:5.2f}s] {threading.current_thread().name} "
                f"joue {event.note:<4} ({event.duree_s:.2f}s, vel={event.vel:.2f})"
            )

        # Lecture temps réel si sounddevice est disponible et qu'on ne veut pas uniquement un fichier
        if sd is not None and self.fichier_sortie is None:
            # sounddevice attend (échantillons, canaux)
            sd.play(onde.T, samplerate=self.sr, blocking=False)

        if self.fichier_sortie is not None:
            debut_ech = max(0, int(round(event.instant_s * self.sr)))
            with self._buffer_lock:
                self._pistes_rendues.append((debut_ech, onde))

    @staticmethod
    def charger_partition(
        chemin_partition: str | Path,
    ) -> tuple[float, list[EvenementNote]]:
        """Charge un fichier JSON de partition et convertit les temps en secondes."""
        donnees: dict[str, Any] = json.loads(
            Path(chemin_partition).read_text(encoding="utf-8")
        )
        tempo_bpm = float(donnees.get("tempo", 120))
        secondes_par_temps = 60.0 / tempo_bpm

        notes_brutes = donnees.get("notes", [])
        if not notes_brutes:
            raise ValueError("La partition ne contient aucune note ('notes').")

        evenements: list[EvenementNote] = []
        for idx, item in enumerate(notes_brutes):
            if "note" not in item:
                raise ValueError(f"Note #{idx} sans champ 'note' : {item}")
            debut_temps = float(item.get("debut", item.get("temps", 0.0)))
            duree_temps = float(item.get("duree", 1.0))
            vel = float(item.get("vel", item.get("velocite", 0.8)))
            evenements.append(
                EvenementNote(
                    instant_s=debut_temps * secondes_par_temps,
                    ordre=idx,
                    note=str(item["note"]),
                    duree_s=max(0.05, duree_temps * secondes_par_temps),
                    vel=vel,
                )
            )

        evenements.sort(key=lambda e: (e.instant_s, e.ordre))
        return tempo_bpm, evenements

    def jouer_partition(self, chemin_partition: str | Path) -> str | None:
        tempo_bpm, evenements = self.charger_partition(chemin_partition)
        fin_prevue_s = max(e.instant_s + e.duree_s for e in evenements)
        self._duree_totale_s = fin_prevue_s + 0.25

        if self.verbose:
            print(
                f"Partition chargée : {len(evenements)} notes à {tempo_bpm:.0f} BPM "
                f"(durée ~{fin_prevue_s:.2f}s) sur {MAX_DOIGTS} threads."
            )

        # Prépare toutes les notes en amont pour éviter toute latence de calcul pendant la lecture
        for ev in evenements:
            self.preparer_onde_note(ev.note, ev.duree_s, ev.vel)

        for d in self.doigts:
            d.start()

        self.t0 = time.monotonic()
        for ev in evenements:
            self.soumettre_evenement(ev)
        self.marquer_fin_partition()

        # Attend la fin de la partition
        reste = self._duree_totale_s - (time.monotonic() - self.t0)
        if reste > 0:
            self.attendre_delai(reste)

        if sd is not None and self.fichier_sortie is None:
            sd.wait()

        self.arreter()
        for d in self.doigts:
            d.join(timeout=1.0)

        if self.verbose:
            resume = ", ".join(f"{d.name}:{d.notes_jouees}" for d in self.doigts)
            print(f"Répartition par thread -> {resume}")

        if self.fichier_sortie is not None:
            return self._exporter_wav()
        return None

    def _exporter_wav(self) -> str:
        total_ech = max(1, int(round(self._duree_totale_s * self.sr)))
        with self._buffer_lock:
            for debut, onde in self._pistes_rendues:
                total_ech = max(total_ech, debut + onde.shape[-1])
            mix = np.zeros((self.canaux, total_ech), dtype=np.float32)
            for debut, onde in self._pistes_rendues:
                fin = debut + onde.shape[-1]
                mix[:, debut:fin] += onde

        crete = float(np.max(np.abs(mix))) if mix.size else 0.0
        if crete > 0.99:
            mix *= 0.99 / crete

        sf.write(self.fichier_sortie, mix.T, self.sr, subtype="PCM_16")
        if self.verbose:
            print(f"Fichier audio généré : {self.fichier_sortie}")
        return str(self.fichier_sortie)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Joue une partition avec 10 threads ('10 doigts')."
    )
    parser.add_argument("fichier_piano", help="Fichier WAV d'une note de piano")
    parser.add_argument("partition", help="Fichier JSON décrivant la partition")
    parser.add_argument(
        "-o",
        "--sortie",
        help="Exporte le mixage dans un fichier WAV au lieu de jouer en direct",
    )
    parser.add_argument(
        "--source",
        help="Note source explicite (ex. E4) pour éviter la détection automatique",
    )
    parser.add_argument(
        "--garder-duree",
        action="store_true",
        help="Conserve la durée lors de la transposition (pitch_shift)",
    )
    parser.add_argument(
        "--silencieux",
        action="store_true",
        help="Désactive les logs de chaque note jouée",
    )
    args = parser.parse_args()

    lecteur = LecteurPartitionThreads(
        fichier_piano=args.fichier_piano,
        note_source=args.source,
        garder_duree=args.garder_duree,
        fichier_sortie=args.sortie,
        verbose=not args.silencieux,
    )
    lecteur.jouer_partition(args.partition)


if __name__ == "__main__":
    main()
