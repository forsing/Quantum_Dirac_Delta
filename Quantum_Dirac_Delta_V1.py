# Quantum_Dirac_Delta 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
==================================================================
Quantum Dirac Delta V1
Discrete Dirac Impulses
First, Second and Third Derivatives
Quantum Derivative Interference
Exact Inclusion Exclusion
Exact Global MAP
==================================================================

Loto 7/39

Python 3.11.13
Qiskit 1.4.4
Apple Silicon M1
16 GB RAM

Lokalna simulacija kvantnog sistema.

Matematicka adaptacija Dirakove delta
funkcije i njenih visih izvoda.

Bez klasicnog ML regresora.
Bez klasifikatora.
Bez matrice tezina W.
Bez projekcije Statevector -> 7 x 39.
Bez slucajnog generisanja kombinacija.
Bez mesanja istorijskih redova.
"""


import random
import math
import itertools

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FAJLOVI
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ================================================================
# GLOBALNA PODESAVANJA
# ================================================================

N = 39
K = 7

QUBITS = 3
DIM = 1 << QUBITS

CHANNELS = 4

MAX_RUN = 4

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

DETAILS = False
INTERNAL_CHECKS = True

EPS = 1.0e-14
ATOL = 1.0e-9

EVALUATION_BATCH = 256

LEFT_SIZE = 19
RIGHT_SIZE = N - LEFT_SIZE

MAP_BLOCK = 256


# ================================================================
# PARAMETRI IMPULSNE MEMORIJE
# ================================================================

MEMORY_DECAYS = (
    0.50,
    0.80,
    0.95,
    0.985,
)


# ================================================================
# PARAMETRI KVANTNOG KOLA
# ================================================================

@dataclass(frozen=True)
class QuantumParameters:

    coupling: float
    phase: float


QUANTUM_GRID = tuple(

    QuantumParameters(
        coupling=coupling,
        phase=phase,
    )

    for coupling in (
        -0.18,
        -0.06,
        0.06,
        0.18,
    )

    for phase in (
        0.35,
        1.10,
        2.10,
    )

)


# ================================================================
# STRUKTURE PODATAKA
# ================================================================

@dataclass
class DerivativeHistory:

    values: np.ndarray
    states: np.ndarray


@dataclass
class QuantumDistribution:

    amplitudes: np.ndarray
    channels: np.ndarray
    factors: np.ndarray
    normalizer: float


@dataclass
class Prediction:

    combination: tuple
    probability: float
    score: float
    checked: int
    enumerated_mass: float


@dataclass
class Result:

    path: Path
    decay: float
    parameters: QuantumParameters
    validation_nll: float
    test_nll: float
    prediction: Prediction
    distribution: QuantumDistribution
    history_size: int


# ================================================================
# POMOCNE FUNKCIJE
# ================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def normalize_rows(values):

    values = np.asarray(values)

    norms = np.linalg.norm(
        values,
        axis=-1,
        keepdims=True,
    )

    require(
        np.all(
            np.isfinite(norms)
        )
        and np.all(
            norms > EPS
        ),
        "Neispravna norma kvantnog stanja."
    )

    return values / norms


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(number)
        for number in combination
    )

    if not values:
        return 0

    longest = 1
    current = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(combination):

    require(
        len(combination) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "NEXT ima duplikate."
    )

    require(
        min(combination) >= 1
        and max(combination) <= N,
        "NEXT je van opsega 1-39."
    )

    require(
        maximum_run(combination) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# ================================================================
# UCITAVANJE CSV
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Nedostaje CSV: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = (
                line.replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
                .replace('"', "")
            )

            tokens = line.split()

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )

            try:

                numbers = tuple(
                    int(token)
                    for token in tokens
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj van opsega."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= 100,
        "Nedovoljno istorijskih kola."
    )

    return draws


def make_indicators(draws):

    indicators = np.zeros(
        (len(draws), N),
        dtype=np.float64,
    )

    indicators[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1.0

    require(
        np.all(
            np.sum(
                indicators,
                axis=1,
            ) == K
        ),
        "Neispravna reprezentacija istorijskih kola."
    )

    return indicators


# ================================================================
# DISKRETNA DIRAKOVA DELTA
# ================================================================

"""
Za svaki broj i formiramo impulsni niz:

d_i(t) =
    1 ako se broj nalazi u kolu t
    0 u suprotnom

Diskretna impulsna memorija:

x_i(t) =
    rho * x_i(t-1)
    + (1-rho) * d_i(t)

Ekvivalentno:

x_i(t) =
    (1-rho) sum_j rho^(t-j) d_i(j)

Ovo je kauzalna konvolucija impulsa
sa eksponencijalnim jezgrom.

Izvodi se aproksimiraju konacnim
razlikama unazad.

Ne koriste se buduca kola.
"""


def impulse_memory(
    indicators,
    decay,
):

    require(
        0.0 <= decay < 1.0,
        "Neispravan faktor impulsne memorije."
    )

    count, size = indicators.shape

    output = np.empty(
        (count, size),
        dtype=np.float64,
    )

    current = np.zeros(
        size,
        dtype=np.float64,
    )

    for index in range(count):

        current = (
            decay * current
            + (1.0 - decay)
            * indicators[index]
        )

        output[index] = current

    return output


# ================================================================
# DISKRETNI IZVODI
# ================================================================

"""
Nulti red:

D0(t) = x(t)

Prvi red:

D1(t) = x(t) - x(t-1)

Drugi red:

D2(t) = x(t) - 2x(t-1) + x(t-2)

Treci red:

D3(t) =
    x(t)
    - 3x(t-1)
    + 3x(t-2)
    - x(t-3)

Opsti izraz:

D_m(t) =
    sum_j (-1)^j C(m,j) x(t-j)

Za negativne vremenske indekse koristi
se nulta impulsna istorija.
"""


def backward_difference(
    values,
    order,
):

    require(
        0 <= order <= 3,
        "Nepodrzan red diskretnog izvoda."
    )

    result = np.zeros_like(
        values,
        dtype=np.float64,
    )

    for lag in range(
        order + 1
    ):

        coefficient = (
            (-1) ** lag
            * math.comb(
                order,
                lag,
            )
        )

        if lag == 0:

            result += (
                coefficient * values
            )

        elif lag < len(values):

            result[lag:] += (
                coefficient
                * values[:-lag]
            )

    return result


# ================================================================
# PRIPREMA KVANTNIH IMPULSNIH STANJA
# ================================================================

"""
Tri kubita daju osam amplituda.

q0 i q1 predstavljaju red izvoda.

q2 je referentni kubit.

Pocetno stanje:

|Psi> =
    Normalize(
        |000>
        + D0 |100>
        + D1 |101>
        + D2 |110>
        + D3 |111>
    )

Redovi imaju razlicite algebarske skale.

D1, D2 i D3 normalizujemo sumom
apsolutnih binomnih koeficijenata.

Normalizacija je deterministicka.
"""


def derivative_states(values):

    shape = values.shape[:-1]

    states = np.zeros(
        shape + (DIM,),
        dtype=np.float64,
    )

    states[..., 0] = 1.0

    states[..., 4] = values[..., 0]
    states[..., 5] = values[..., 1]
    states[..., 6] = values[..., 2]
    states[..., 7] = values[..., 3]

    return normalize_rows(
        states
    )


def build_derivative_history(
    indicators,
    decay,
):

    memory = impulse_memory(
        indicators,
        decay,
    )

    d0 = backward_difference(
        memory,
        0,
    )

    d1 = backward_difference(
        memory,
        1,
    )

    d2 = backward_difference(
        memory,
        2,
    )

    d3 = backward_difference(
        memory,
        3,
    )

    values = np.stack(
        (
            d0,
            d1 / 2.0,
            d2 / 4.0,
            d3 / 8.0,
        ),
        axis=-1,
    )

    require(
        np.all(
            np.isfinite(values)
        ),
        "Neispravni diskretni izvodi."
    )

    states = derivative_states(
        values
    )

    norms = np.sum(
        states ** 2,
        axis=-1,
    )

    require(
        np.allclose(
            norms,
            1.0,
            atol=ATOL,
            rtol=0.0,
        ),
        "Impulsna stanja nisu normalizovana."
    )

    return DerivativeHistory(
        values=values,
        states=states,
    )


# ================================================================
# QISKIT KVANTNI PROPAGATOR
# ================================================================

"""
Fazna transformacija odredjuje relativne
faze redova diskretnih izvoda.

Kontrolisane faze:

CP(phi)
CP(-phi/2)
MCP(phi/3)

Rotacija referentnog kubita omogucava
interferenciju sa istorijskim impulsima.

Hadamardova transformacija nad q0 i q1
povezuje cetiri reda izvoda.

Konacna projekcija pomocnog kubita:

q2 = 0

daje cetiri kompleksne amplitude
interferencionih kanala.
"""


@lru_cache(maxsize=None)
def derivative_circuit(
    parameters,
):

    phase = float(
        parameters.phase
    )

    coupling = float(
        parameters.coupling
    )

    circuit = QuantumCircuit(
        QUBITS,
        name="DiracDerivative",
    )

    # Relativna faza impulsne grane.

    circuit.p(
        phase / 5.0,
        2,
    )

    # Prvi red i deo treceg reda.

    circuit.cp(
        phase,
        2,
        0,
    )

    # Drugi red i deo treceg reda.

    circuit.cp(
        -phase / 2.0,
        2,
        1,
    )

    # Posebna faza treceg reda.

    circuit.mcp(
        phase / 3.0,
        [2, 1],
        0,
    )

    # Referentna interferencija.

    angle = (
        -2.0
        * math.atan(coupling)
    )

    circuit.ry(
        angle,
        2,
    )

    # Walsh-Hadamard interferencija
    # cetiri reda izvoda.

    circuit.h(0)
    circuit.h(1)

    return circuit


@lru_cache(maxsize=None)
def derivative_operator(
    parameters,
):

    circuit = derivative_circuit(
        parameters
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    require(
        np.allclose(
            operator.conj().T
            @ operator,
            np.eye(DIM),
            atol=ATOL,
            rtol=0.0,
        ),
        "Diracov kvantni operator nije unitaran."
    )

    # Qiskit little-endian raspored.
    # Izlazna stanja 0..3 imaju q2 = 0.

    success = operator[
        :CHANNELS,
        :,
    ].copy()

    failure = operator[
        CHANNELS:,
        :,
    ].copy()

    completeness = (
        success.conj().T @ success
        + failure.conj().T @ failure
    )

    require(
        np.allclose(
            completeness,
            np.eye(DIM),
            atol=ATOL,
            rtol=0.0,
        ),
        "Kvantni instrument nije kompletan."
    )

    return success


# ================================================================
# GRUPNA QISKIT EVOLUCIJA
# ================================================================

def quantum_amplitudes_batch(
    states,
    parameters,
):

    operator = derivative_operator(
        parameters
    )

    shape = states.shape[:-1]

    evolved = (
        states.reshape(
            -1,
            DIM,
        )
        @ operator.T
    )

    return evolved.reshape(
        shape + (CHANNELS,)
    )


def quantum_amplitudes_direct(
    state,
    parameters,
):

    circuit = derivative_circuit(
        parameters
    )

    initial = Statevector(
        np.asarray(
            state,
            dtype=np.complex128,
        )
    )

    evolved = initial.evolve(
        circuit
    )

    amplitudes = np.asarray(
        evolved.data[:CHANNELS],
        dtype=np.complex128,
    )

    require(
        np.all(
            np.isfinite(amplitudes)
        ),
        "Neispravne Qiskit amplitude."
    )

    return amplitudes


def channel_probabilities(
    amplitudes,
):

    probabilities = (
        np.abs(amplitudes) ** 2
    )

    success_mass = np.sum(
        probabilities,
        axis=-1,
    )

    require(
        np.all(
            np.isfinite(success_mass)
        ),
        "Neispravna masa interferencionog registra."
    )

    require(
        np.all(
            success_mass > EPS
        ),
        "Interferencioni registar ima nultu masu."
    )

    require(
        np.max(success_mass)
        <= 1.0 + ATOL,
        "Kvantna masa je veca od jedan."
    )

    # Zadrzava se masa uslovne grane.
    # Zajednicka normalizacija se izvrsava
    # tek nad kompletnim sedmorkama.

    return probabilities


# ================================================================
# ZAJEDNICKA RASPODELA CETIRI KANALA
# ================================================================

"""
Svaki broj i ima cetiri kvantna izlaza:

q_i(0), q_i(1), q_i(2), q_i(3)

Za sedmorku S sumiraju se zajednicki
ishodi koji obuhvataju sva cetiri kanala.

Ovo je konstrukcija prediktivnog modela.

Ne predstavlja dodatno ogranicenje
originalnih loto brojeva.

Svaka sedmorka moze imati pozitivnu masu.

Koristimo princip ukljucenja i iskljucenja.

Za neprazan podskup kanala B:

f_i(B) = sum_{c in B} q_i(c)

Tezina kombinacije:

W(S) =
    sum_{B != empty}
    (-1)^(4-|B|)
    product_{i in S} f_i(B)

Ukupno postoji 15 nepraznih podskupova.

Interferencija unutar svakog broja nastaje
pre kvadriranja Qiskit amplituda.

Ukljucenje i iskljucenje zatim sabira
verovatnoce dozvoljenih zajednickih ishoda.
"""


CHANNEL_SUBSETS = tuple(
    range(
        1,
        1 << CHANNELS,
    )
)

SUBSET_COUNT = len(
    CHANNEL_SUBSETS
)


def build_subset_table():

    table = np.zeros(
        (SUBSET_COUNT, CHANNELS),
        dtype=np.float64,
    )

    signs = np.empty(
        SUBSET_COUNT,
        dtype=np.float64,
    )

    for row, mask in enumerate(
        CHANNEL_SUBSETS
    ):

        for channel in range(
            CHANNELS
        ):

            if mask & (
                1 << channel
            ):

                table[
                    row,
                    channel,
                ] = 1.0

        signs[row] = (
            (-1.0)
            ** (
                CHANNELS
                - int(mask).bit_count()
            )
        )

    return (
        table,
        signs,
    )


SUBSET_TABLE, SUBSET_SIGNS = (
    build_subset_table()
)


def build_subset_factors(
    channels,
):

    factors = (
        channels
        @ SUBSET_TABLE.T
    )

    require(
        np.all(
            np.isfinite(factors)
        ),
        "Neispravni faktori podskupova."
    )

    require(
        np.min(factors) >= 0.0,
        "Negativna verovatnoca podskupa."
    )

    return factors


# ================================================================
# EGZAKTNA NORMALIZACIJA RASPODELE
# ================================================================

"""
Za svaki od 15 podskupova kanala:

E_B(z) =
    product_i (1 + f_i(B) z)

Koeficijent sedmog stepena:

e_7(B) =
    sum_{|S|=7} product_{i in S} f_i(B)

Ukupna normalizacija:

Z =
    sum_B (-1)^(4-|B|) e_7(B)

Konacna raspodela:

P(S) = W(S) / Z

Normalizacija obuhvata svih 15.380.937
razlicitih kombinacija.

Tokom treninga nije potrebna eksplicitna
enumeracija kompletnog prostora.
"""


def normalization_batch(
    factors,
    count=K,
):

    batch, size, subset_count = (
        factors.shape
    )

    require(
        subset_count == SUBSET_COUNT,
        "Neispravan broj podskupova kanala."
    )

    coefficients = np.zeros(
        (
            batch,
            count + 1,
            subset_count,
        ),
        dtype=np.float64,
    )

    coefficients[:, 0, :] = 1.0

    for index in range(size):

        limit = min(
            count,
            index + 1,
        )

        coefficients[
            :,
            1:limit + 1,
            :,
        ] += (
            coefficients[
                :,
                :limit,
                :,
            ].copy()
            * factors[
                :,
                index:index + 1,
                :,
            ]
        )

    normalizer = (
        coefficients[
            :,
            count,
            :,
        ]
        @ SUBSET_SIGNS
    )

    require(
        np.all(
            np.isfinite(normalizer)
        ),
        "Normalizacija sadrzi neispravne vrednosti."
    )

    require(
        np.all(
            normalizer > EPS
        ),
        "Masa sektora sedam je nula."
    )

    return normalizer


# ================================================================
# ISTORIJSKE KOMBINACIJE
# ================================================================

def observed_scores_batch(
    factors,
    draws,
):

    batch = len(draws)

    rows = np.arange(
        batch
    )[:, None]

    selected = factors[
        rows,
        draws - 1,
    ]

    products = np.prod(
        selected,
        axis=1,
    )

    scores = (
        products
        @ SUBSET_SIGNS
    )

    require(
        np.all(
            np.isfinite(scores)
        ),
        "Neispravna istorijska kvantna masa."
    )

    require(
        np.min(scores) >= -1.0e-10,
        "Negativna istorijska kvantna masa."
    )

    return np.maximum(
        scores,
        0.0,
    )


# ================================================================
# NEZAVISNA DIREKTNA VEROVATNOCA
# ================================================================

"""
Drugi nacin racunanja verovatnoce koristi
dinamicko programiranje nad maskom kanala.

DP(mask) predstavlja ukupnu masu ishoda
koji su do sada pokrili upravo zadate kanale.

Za svaki izabrani broj dodaje se jedan
od cetiri kvantna ishoda.

Konacno stanje 1111 predstavlja pojavljivanje
svih cetiri kanala.

Ovaj postupak je nezavisan od formule
ukljucenja i iskljucenja.
"""


def direct_coverage_score(
    channels,
    indices,
):

    dimension = (
        1 << CHANNELS
    )

    current = np.zeros(
        dimension,
        dtype=np.float64,
    )

    current[0] = 1.0

    for index in indices:

        updated = np.zeros_like(
            current
        )

        for mask in range(
            dimension
        ):

            if current[mask] == 0.0:
                continue

            for channel in range(
                CHANNELS
            ):

                next_mask = (
                    mask
                    | (1 << channel)
                )

                updated[next_mask] += (
                    current[mask]
                    * channels[
                        int(index),
                        channel,
                    ]
                )

        current = updated

    return float(
        current[-1]
    )


def combination_probability(
    distribution,
    combination,
):

    indices = (
        np.asarray(
            combination,
            dtype=np.int64,
        ) - 1
    )

    score = direct_coverage_score(
        distribution.channels,
        indices,
    )

    return float(
        score
        / distribution.normalizer
    )


# ================================================================
# NEGATIVE LOG LIKELIHOOD
# ================================================================

def evaluate_losses(
    history,
    draws,
    parameters,
    end,
):

    require(
        0 < end < len(draws),
        "Neispravan broj istorijskih prelaza."
    )

    losses = np.empty(
        end,
        dtype=np.float64,
    )

    for start in range(
        0,
        end,
        EVALUATION_BATCH,
    ):

        stop = min(
            start + EVALUATION_BATCH,
            end,
        )

        # Stanje nakon poznatog kola t.

        states = history.states[
            start:stop
        ]

        # Stvarni rezultat narednog kola.

        targets = draws[
            start + 1:stop + 1
        ]

        amplitudes = (
            quantum_amplitudes_batch(
                states,
                parameters,
            )
        )

        channels = channel_probabilities(
            amplitudes
        )

        factors = build_subset_factors(
            channels
        )

        normalizers = normalization_batch(
            factors,
            K,
        )

        observed = observed_scores_batch(
            factors,
            targets,
        )

        require(
            np.all(
                observed
                <= normalizers + ATOL
            ),
            "Verovatnoca istorijskog kola je veca od jedan."
        )

        current = np.full(
            len(observed),
            math.inf,
            dtype=np.float64,
        )

        positive = observed > 0.0

        current[positive] = (
            np.log(
                normalizers[positive]
            )
            - np.log(
                observed[positive]
            )
        )

        require(
            not np.any(
                np.isnan(current)
            ),
            "NLL sadrzi NaN."
        )

        losses[
            start:stop
        ] = current

    return losses


# ================================================================
# HRONOLOSKA PODELA
# ================================================================

def chronological_split(
    transition_count,
):

    train_end = int(
        transition_count
        * TRAIN_RATIO
    )

    validation_end = int(
        transition_count
        * (
            TRAIN_RATIO
            + VALID_RATIO
        )
    )

    require(
        0 < train_end
        < validation_end
        < transition_count,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end,
    )


# ================================================================
# UCENJE PARAMETARA KVANTNOG KOLA
# ================================================================

def build_loss_table(
    history,
    draws,
    end,
):

    table = {}

    for parameters in QUANTUM_GRID:

        table[parameters] = (
            evaluate_losses(
                history,
                draws,
                parameters,
                end,
            )
        )

    return table


def choose_quantum_parameters(
    table,
    end,
):

    best_parameters = None
    best_nll = math.inf

    for parameters, losses in table.items():

        require(
            0 < end <= len(losses),
            "Neispravan interval treninga."
        )

        nll = float(
            np.mean(
                losses[:end]
            )
        )

        if nll < best_nll:

            best_nll = nll

            best_parameters = (
                parameters
            )

    require(
        best_parameters is not None,
        "Nisu izabrani parametri kvantnog kola."
    )

    return (
        best_parameters,
        best_nll,
    )


# ================================================================
# VALIDACIJA IMPULSNE MEMORIJE
# ================================================================

def select_memory(
    indicators,
    draws,
    train_end,
    validation_end,
):

    available_indicators = indicators[
        :validation_end + 1
    ]

    available_draws = draws[
        :validation_end + 1
    ]

    best_decay = None
    best_validation = math.inf

    for decay in MEMORY_DECAYS:

        history = (
            build_derivative_history(
                available_indicators,
                decay,
            )
        )

        table = build_loss_table(
            history,
            available_draws,
            validation_end,
        )

        parameters, training_nll = (
            choose_quantum_parameters(
                table,
                train_end,
            )
        )

        validation_nll = float(
            np.mean(
                table[parameters][
                    train_end:validation_end
                ]
            )
        )

        if DETAILS:

            print(
                f"DECAY {decay:.4f} | "
                f"COUPLING {parameters.coupling:.4f} | "
                f"PHASE {parameters.phase:.4f} | "
                f"TRAIN {training_nll:.8f} | "
                f"VAL {validation_nll:.8f}"
            )

        if validation_nll < best_validation:

            best_validation = (
                validation_nll
            )

            best_decay = decay

        del table
        del history

    require(
        best_decay is not None,
        "Nije izabrana impulsna memorija."
    )

    return (
        best_decay,
        best_validation,
    )


# ================================================================
# NEZAVISNI TEST I ZAVRSNO UCENJE
# ================================================================

def evaluate_and_refit(
    history,
    draws,
    validation_end,
):

    transition_count = (
        len(draws) - 1
    )

    table = build_loss_table(
        history,
        draws,
        transition_count,
    )

    # Izbor parametara bez test rezultata.

    test_parameters, _ = (
        choose_quantum_parameters(
            table,
            validation_end,
        )
    )

    test_nll = float(
        np.mean(
            table[test_parameters][
                validation_end:
            ]
        )
    )

    # Zavrsno ucenje koristi celu istoriju.

    final_parameters, final_nll = (
        choose_quantum_parameters(
            table,
            transition_count,
        )
    )

    return (
        final_parameters,
        test_nll,
        final_nll,
    )


# ================================================================
# DIREKTNA QISKIT NEXT PREDIKCIJA
# ================================================================

def build_next_distribution(
    history,
    parameters,
):

    states = history.states[-1]

    amplitudes = np.empty(
        (N, CHANNELS),
        dtype=np.complex128,
    )

    # Svih 39 istorijskih impulsnih stanja
    # prolazi direktno kroz Qiskit Statevector.

    for index in range(N):

        amplitudes[index] = (
            quantum_amplitudes_direct(
                states[index],
                parameters,
            )
        )

    reference = quantum_amplitudes_batch(
        states,
        parameters,
    )

    require(
        np.allclose(
            amplitudes,
            reference,
            atol=ATOL,
            rtol=0.0,
        ),
        "Direktne Qiskit amplitude nisu saglasne."
    )

    channels = channel_probabilities(
        amplitudes
    )

    factors = build_subset_factors(
        channels
    )

    normalizer = float(
        normalization_batch(
            factors[None, :, :],
            K,
        )[0]
    )

    return QuantumDistribution(
        amplitudes=amplitudes,
        channels=channels,
        factors=factors,
        normalizer=normalizer,
    )


# ================================================================
# EGZAKTNI GLOBALNI MAP
# ================================================================

"""
Prostor brojeva delimo na dve polovine.

L = {1,...,19}
R = {20,...,39}

Svaka kombinacija ima jedinstvenu podelu:

S = A union B

|A| + |B| = 7

Za svaki podskup kanala T:

F_A(T) = product_{i in A} f_i(T)
F_B(T) = product_{i in B} f_i(T)

Zajednicka tezina:

W(A union B) =
    sum_T sign(T) F_A(T) F_B(T)

Time se svih 15 kombinatornih doprinosa
racuna blokovskim mnozenjem.

Pretraga proverava svih 15.380.937 sedmorki.

Nije potrebno cuvati sve sedmorke
istovremeno u RAM memoriji.
"""


@lru_cache(maxsize=None)
def subset_indices(
    size,
    count,
):

    if count == 0:

        return np.empty(
            (1, 0),
            dtype=np.int16,
        )

    if count < 0 or count > size:

        return np.empty(
            (0, max(count, 0)),
            dtype=np.int16,
        )

    values = np.asarray(
        list(
            itertools.combinations(
                range(size),
                count,
            )
        ),
        dtype=np.int16,
    )

    return values.reshape(
        -1,
        count,
    )


def subset_products(
    factors,
    indices,
):

    rows = len(indices)

    output = np.ones(
        (rows, SUBSET_COUNT),
        dtype=np.float64,
    )

    for position in range(
        indices.shape[1]
    ):

        output *= factors[
            indices[:, position]
        ]

    return output


def subset_masks(
    indices,
):

    masks = np.zeros(
        len(indices),
        dtype=np.uint64,
    )

    for position in range(
        indices.shape[1]
    ):

        masks |= (
            np.uint64(1)
            << indices[
                :,
                position,
            ].astype(
                np.uint64
            )
        )

    return masks


def valid_internal_masks(
    masks,
    max_run,
):

    overlap = masks.copy()

    for shift in range(
        1,
        max_run + 1,
    ):

        overlap &= (
            masks
            >> np.uint64(shift)
        )

    return overlap == 0


def boundary_runs(
    masks,
    size,
    from_end,
):

    runs = np.zeros(
        len(masks),
        dtype=np.int8,
    )

    active = np.ones(
        len(masks),
        dtype=np.bool_,
    )

    for offset in range(
        min(size, K)
    ):

        position = (
            size - 1 - offset
            if from_end
            else offset
        )

        selected = (
            (
                masks
                >> np.uint64(position)
            )
            & np.uint64(1)
        ).astype(
            np.bool_
        )

        active &= selected

        runs += active.astype(
            np.int8
        )

    return runs


def decode_selected_subsets(
    left,
    right,
    left_size,
):

    return (
        tuple(
            int(value) + 1
            for value in left
        )
        + tuple(
            int(value)
            + left_size
            + 1
            for value in right
        )
    )


# ================================================================
# BLOKOVSKA PRETRAGA
# ================================================================

def exact_global_map(
    distribution,
    size=N,
    count=K,
    left_size=LEFT_SIZE,
    max_run=MAX_RUN,
):

    require(
        0 < left_size < size,
        "Neispravna podela prostora."
    )

    right_size = (
        size - left_size
    )

    left_factors = (
        distribution.factors[
            :left_size
        ]
    )

    right_factors = (
        distribution.factors[
            left_size:
        ]
    )

    best_score = -math.inf
    best_combination = None

    total_mass = 0.0
    checked = 0

    for left_count in range(
        count + 1
    ):

        right_count = (
            count - left_count
        )

        if left_count > left_size:
            continue

        if right_count > right_size:
            continue

        left = subset_indices(
            left_size,
            left_count,
        )

        right = subset_indices(
            right_size,
            right_count,
        )

        if len(left) == 0:
            continue

        if len(right) == 0:
            continue

        left_products = subset_products(
            left_factors,
            left,
        )

        right_products = subset_products(
            right_factors,
            right,
        )

        # Ukljucenje i iskljucenje.

        left_products *= (
            SUBSET_SIGNS[None, :]
        )

        left_masks = subset_masks(
            left
        )

        right_masks = subset_masks(
            right
        )

        left_valid = valid_internal_masks(
            left_masks,
            max_run,
        )

        right_valid = valid_internal_masks(
            right_masks,
            max_run,
        )

        left_runs = boundary_runs(
            left_masks,
            left_size,
            from_end=True,
        )

        right_runs = boundary_runs(
            right_masks,
            right_size,
            from_end=False,
        )

        checked += (
            len(left)
            * len(right)
        )

        # Ogranicenje velicine privremenih nizova.

        block_rows = min(
            MAP_BLOCK,
            max(
                1,
                500000 // len(right),
            ),
        )

        right_transposed = (
            np.ascontiguousarray(
                right_products.T
            )
        )

        for start in range(
            0,
            len(left),
            block_rows,
        ):

            stop = min(
                start + block_rows,
                len(left),
            )

            scores = (
                left_products[
                    start:stop
                ]
                @ right_transposed
            )

            require(
                np.min(scores) >= -1.0e-9,
                "Negativna masa u globalnoj pretrazi."
            )

            np.maximum(
                scores,
                0.0,
                out=scores,
            )

            # Ukupna masa svih kombinacija
            # pre ogranicenja dozvoljenog NEXT.

            total_mass += float(
                np.sum(
                    scores,
                    dtype=np.float64,
                )
            )

            invalid = (
                (
                    ~left_valid[
                        start:stop,
                        None,
                    ]
                )
                | (
                    ~right_valid[
                        None,
                        :,
                    ]
                )
                | (
                    left_runs[
                        start:stop,
                        None,
                    ]
                    + right_runs[
                        None,
                        :,
                    ]
                    > max_run
                )
            )

            scores[invalid] = -np.inf

            flat_index = int(
                np.argmax(scores)
            )

            row, column = (
                np.unravel_index(
                    flat_index,
                    scores.shape,
                )
            )

            score = float(
                scores[row, column]
            )

            if not np.isfinite(score):
                continue

            if score <= best_score:
                continue

            combination = (
                decode_selected_subsets(
                    left[start + row],
                    right[column],
                    left_size,
                )
            )

            best_score = score

            best_combination = (
                combination
            )

    require(
        checked == math.comb(size, count),
        "Nisu pregledane sve kombinacije."
    )

    require(
        best_combination is not None,
        "Globalni MAP nema dozvoljeno resenje."
    )

    require(
        math.isclose(
            total_mass,
            distribution.normalizer,
            rel_tol=1.0e-8,
            abs_tol=1.0e-8,
        ),
        "Enumeracija i kombinatorna normalizacija nisu saglasne."
    )

    require(
        len(best_combination) == count,
        "MAP ima pogresnu kardinalnost."
    )

    require(
        maximum_run(best_combination)
        <= max_run,
        "MAP ima nedozvoljen uzastopni niz."
    )

    if size == N and count == K:

        verify_combination(
            best_combination
        )

    # Nezavisna provera preko stanja
    # pokrivenosti cetiri kanala.

    indices = (
        np.asarray(
            best_combination,
            dtype=np.int64,
        ) - 1
    )

    direct_score = direct_coverage_score(
        distribution.channels,
        indices,
    )

    require(
        math.isclose(
            direct_score,
            best_score,
            rel_tol=1.0e-8,
            abs_tol=1.0e-12,
        ),
        "Direktna kanalna raspodela i MAP nisu saglasni."
    )

    probability = (
        direct_score
        / distribution.normalizer
    )

    require(
        0.0 < probability <= 1.0 + ATOL,
        "Neispravna NEXT verovatnoca."
    )

    return Prediction(
        combination=best_combination,
        probability=probability,
        score=direct_score,
        checked=checked,
        enumerated_mass=total_mass,
    )


# ================================================================
# INTERNA PROVERA DISKRETNIH IZVODA
# ================================================================

def check_discrete_derivatives():

    impulse = np.zeros(
        (10, 1),
        dtype=np.float64,
    )

    impulse[0, 0] = 1.0

    first = backward_difference(
        impulse,
        1,
    )[:, 0]

    second = backward_difference(
        impulse,
        2,
    )[:, 0]

    third = backward_difference(
        impulse,
        3,
    )[:, 0]

    require(
        np.allclose(
            first[:2],
            [1.0, -1.0],
            atol=ATOL,
        ),
        "Prvi diskretni izvod nije ispravan."
    )

    require(
        np.allclose(
            second[:3],
            [1.0, -2.0, 1.0],
            atol=ATOL,
        ),
        "Drugi diskretni izvod nije ispravan."
    )

    require(
        np.allclose(
            third[:4],
            [1.0, -3.0, 3.0, -1.0],
            atol=ATOL,
        ),
        "Treci diskretni izvod nije ispravan."
    )

    require(
        abs(
            float(np.sum(first))
        ) < ATOL,
        "Prvi izvod impulsa nema nultu sumu."
    )

    require(
        abs(
            float(np.sum(second))
        ) < ATOL,
        "Drugi izvod impulsa nema nultu sumu."
    )

    require(
        abs(
            float(np.sum(third))
        ) < ATOL,
        "Treci izvod impulsa nema nultu sumu."
    )

    # Treci izvod kvadratnog niza mora
    # biti nula nakon pocetnih granica.

    coordinates = np.arange(
        20,
        dtype=np.float64,
    )

    quadratic = (
        coordinates ** 2
    )[:, None]

    third_quadratic = backward_difference(
        quadratic,
        3,
    )

    require(
        np.allclose(
            third_quadratic[3:],
            0.0,
            atol=ATOL,
        ),
        "Treci izvod kvadratnog niza nije nula."
    )


# ================================================================
# INTERNA PROVERA QISKIT AMPLITUDA
# ================================================================

def check_quantum_interference():

    sample = np.asarray(
        [
            [0.00, 0.00, 0.00, 0.00],
            [0.30, 0.12, 0.05, -0.03],
            [0.60, -0.20, 0.10, 0.04],
            [0.12, 0.03, -0.07, 0.09],
        ],
        dtype=np.float64,
    )

    states = derivative_states(
        sample
    )

    for parameters in QUANTUM_GRID:

        batch = quantum_amplitudes_batch(
            states,
            parameters,
        )

        for index, state in enumerate(
            states
        ):

            direct = quantum_amplitudes_direct(
                state,
                parameters,
            )

            require(
                np.allclose(
                    direct,
                    batch[index],
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Qiskit i grupna evolucija nisu saglasne."
            )

        probabilities = (
            channel_probabilities(
                batch
            )
        )

        require(
            np.min(probabilities)
            >= 0.0,
            "Negativna kanalna verovatnoca."
        )


# ================================================================
# INTERNA PROVERA PRINCIPA UKLJUCENJA I ISKLJUCENJA
# ================================================================

def check_inclusion_exclusion():

    coordinates = np.arange(
        7 * CHANNELS,
        dtype=np.float64,
    ).reshape(
        7,
        CHANNELS,
    )

    amplitudes = (
        1.0
        + 0.25
        * np.sin(
            coordinates * 0.713
        )
    )

    amplitudes = normalize_rows(
        amplitudes
    )

    channels = (
        np.abs(amplitudes) ** 2
    )

    factors = build_subset_factors(
        channels
    )

    inclusion_exclusion = float(
        np.prod(
            factors,
            axis=0,
        )
        @ SUBSET_SIGNS
    )

    direct = direct_coverage_score(
        channels,
        range(7),
    )

    # Potpuna provera svih 4^7 kanalnih ishoda.

    brute = 0.0

    for outcomes in itertools.product(
        range(CHANNELS),
        repeat=7,
    ):

        if len(set(outcomes)) != CHANNELS:
            continue

        probability = math.prod(

            channels[index, outcome]

            for index, outcome in enumerate(
                outcomes
            )
        )

        brute += float(
            probability
        )

    require(
        math.isclose(
            inclusion_exclusion,
            direct,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12,
        ),
        "Ukljucenje i iskljucenje nije saglasno sa DP."
    )

    require(
        math.isclose(
            inclusion_exclusion,
            brute,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12,
        ),
        "Kanalna raspodela nije saglasna sa enumeracijom."
    )


# ================================================================
# INTERNA PROVERA NORMALIZACIJE I MAP
# ================================================================

def check_exact_distribution():

    size = 13
    count = 5
    left_size = 6
    max_run = 3

    coordinates = np.arange(
        size * CHANNELS,
        dtype=np.float64,
    ).reshape(
        size,
        CHANNELS,
    )

    states = derivative_states(
        0.31
        * np.sin(
            coordinates * 0.419
        )
    )

    parameters = QuantumParameters(
        coupling=0.18,
        phase=1.10,
    )

    amplitudes = quantum_amplitudes_batch(
        states,
        parameters,
    )

    channels = channel_probabilities(
        amplitudes
    )

    factors = build_subset_factors(
        channels
    )

    normalizer = float(
        normalization_batch(
            factors[None, :, :],
            count,
        )[0]
    )

    distribution = QuantumDistribution(
        amplitudes=amplitudes,
        channels=channels,
        factors=factors,
        normalizer=normalizer,
    )

    brute_mass = 0.0
    brute_maximum = -math.inf

    for combination in itertools.combinations(
        range(1, size + 1),
        count,
    ):

        indices = [
            number - 1
            for number in combination
        ]

        score = direct_coverage_score(
            channels,
            indices,
        )

        brute_mass += score

        if (
            maximum_run(combination)
            <= max_run
        ):

            brute_maximum = max(
                brute_maximum,
                score,
            )

    require(
        math.isclose(
            normalizer,
            brute_mass,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Normalizacija nije jednaka potpunoj pretrazi."
    )

    prediction = exact_global_map(
        distribution,
        size=size,
        count=count,
        left_size=left_size,
        max_run=max_run,
    )

    require(
        math.isclose(
            prediction.score,
            brute_maximum,
            rel_tol=1.0e-8,
            abs_tol=1.0e-12,
        ),
        "Globalni MAP nije jednak potpunoj pretrazi."
    )


# ================================================================
# INTERNA PROVERA GRANICNOG SLUCAJA
# ================================================================

def check_symmetric_boundary():

    channels = np.full(
        (N, CHANNELS),
        1.0 / CHANNELS,
        dtype=np.float64,
    )

    factors = build_subset_factors(
        channels
    )

    normalizer = float(
        normalization_batch(
            factors[None, :, :],
            K,
        )[0]
    )

    # Verovatnoca da se sva cetiri kanala
    # pojave u sedam nezavisnih izbora.

    coverage = sum(

        (-1.0) ** (CHANNELS - selected)
        * math.comb(
            CHANNELS,
            selected,
        )
        * (
            selected / CHANNELS
        ) ** K

        for selected in range(
            CHANNELS + 1
        )
    )

    expected = (
        TOTAL_COMBINATIONS
        * coverage
    )

    require(
        math.isclose(
            normalizer,
            expected,
            rel_tol=1.0e-9,
            abs_tol=1.0e-7,
        ),
        "Simetricni granicni slucaj nije ispravan."
    )


# ================================================================
# INTERNA PROVERA HRONOLOGIJE
# ================================================================

def check_chronology():

    draws = np.asarray(
        [
            [1, 5, 9, 14, 21, 26, 39],
            [2, 6, 10, 15, 22, 27, 38],
            [3, 7, 11, 16, 23, 28, 37],
            [4, 8, 12, 17, 24, 29, 36],
            [5, 9, 13, 18, 25, 30, 35],
            [6, 10, 14, 19, 26, 31, 34],
        ],
        dtype=np.int64,
    )

    indicators = make_indicators(
        draws
    )

    parameters = QUANTUM_GRID[0]

    for decay in MEMORY_DECAYS:

        complete = (
            build_derivative_history(
                indicators,
                decay,
            )
        )

        complete_losses = evaluate_losses(
            complete,
            draws,
            parameters,
            len(draws) - 1,
        )

        for end in range(
            2,
            len(draws) + 1,
        ):

            prefix = (
                build_derivative_history(
                    indicators[:end],
                    decay,
                )
            )

            require(
                np.allclose(
                    prefix.values,
                    complete.values[:end],
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Buduca kola menjaju diskretne izvode."
            )

            require(
                np.allclose(
                    prefix.states,
                    complete.states[:end],
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Buduca kola menjaju kvantna stanja."
            )

            losses = evaluate_losses(
                prefix,
                draws[:end],
                parameters,
                end - 1,
            )

            require(
                np.allclose(
                    losses,
                    complete_losses[
                        :end - 1
                    ],
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Buduca kola menjaju ranije predikcije."
            )


# ================================================================
# INTERNE PROVERE
# ================================================================

def run_internal_checks():

    check_discrete_derivatives()

    check_quantum_interference()

    check_inclusion_exclusion()

    check_symmetric_boundary()

    check_exact_distribution()

    check_chronology()

    if DETAILS:

        print(
            "INTERNE PROVERE | OK"
        )


# ================================================================
# OBRADA JEDNOG CSV FAJLA
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    indicators = make_indicators(
        draws
    )

    transition_count = (
        len(draws) - 1
    )

    train_end, validation_end = (
        chronological_split(
            transition_count
        )
    )

    # ------------------------------------------------------------
    # 1. Hronoloska validacija impulsne memorije.
    # ------------------------------------------------------------

    decay, validation_nll = (
        select_memory(
            indicators,
            draws,
            train_end,
            validation_end,
        )
    )

    # ------------------------------------------------------------
    # 2. Impulsi i izvodi kompletne istorije.
    # ------------------------------------------------------------

    history = build_derivative_history(
        indicators,
        decay,
    )

    require(
        len(history.states) - 1
        == transition_count,
        "Nisu obradjeni svi istorijski prelazi."
    )

    # ------------------------------------------------------------
    # 3. Nezavisan test i zavrsno ucenje.
    # ------------------------------------------------------------

    (
        final_parameters,
        test_nll,
        final_nll,
    ) = evaluate_and_refit(
        history,
        draws,
        validation_end,
    )

    # ------------------------------------------------------------
    # 4. Direktna Qiskit NEXT raspodela.
    # ------------------------------------------------------------

    distribution = (
        build_next_distribution(
            history,
            final_parameters,
        )
    )

    # ------------------------------------------------------------
    # 5. Egzaktna pretraga svih sedmorki.
    # ------------------------------------------------------------

    prediction = exact_global_map(
        distribution
    )

    require(
        prediction.checked
        == TOTAL_COMBINATIONS,
        "Nepotpuna pretraga svih kombinacija."
    )

    if DETAILS:

        print(
            f"ISTORIJA    | {len(draws)}"
        )

        print(
            f"PRELAZI     | {transition_count}"
        )

        print(
            f"DECAY       | {decay:.6f}"
        )

        print(
            f"COUPLING    | {final_parameters.coupling:.6f}"
        )

        print(
            f"PHASE       | {final_parameters.phase:.6f}"
        )

        print(
            f"FINAL NLL   | {final_nll:.8f}"
        )

        print(
            f"NORMALIZER  | {distribution.normalizer:.12e}"
        )

        print(
            f"ENUM MASS   | {prediction.enumerated_mass:.12e}"
        )

        print(
            f"CHECKED     | {prediction.checked}"
        )

        print(
            f"P(NEXT)     | {prediction.probability:.12e}"
        )

    return Result(
        path=path,
        decay=decay,
        parameters=final_parameters,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        distribution=distribution,
        history_size=len(draws),
    )


# ================================================================
# PROVERA ISTIH NEXT REZULTATA
# ================================================================

def check_identical_predictions(results):

    for first, second in itertools.combinations(
        results,
        2,
    ):

        if (
            first.prediction.combination
            != second.prediction.combination
        ):

            continue

        distribution_a = (
            first.distribution
        )

        distribution_b = (
            second.distribution
        )

        same_channels = np.allclose(
            distribution_a.channels,
            distribution_b.channels,
            atol=1.0e-12,
            rtol=1.0e-10,
        )

        same_amplitudes = np.allclose(
            distribution_a.amplitudes,
            distribution_b.amplitudes,
            atol=1.0e-12,
            rtol=1.0e-10,
        )

        print()

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(
            first.path.name
        )

        print(
            second.path.name
        )

        if same_channels:

            print(
                "UPOZORENJE | Jednake kanalne raspodele."
            )

            print(
                "Proveriti ulaze i mogucu degeneraciju."
            )

        else:

            print(
                "Razlicite kanalne raspodele daju isti MAP."
            )

        if DETAILS:

            print(
                f"ISTORIJA A | {first.history_size}"
            )

            print(
                f"ISTORIJA B | {second.history_size}"
            )

            print(
                f"ISTE AMPLITUDE | {same_amplitudes}"
            )

            print(
                f"P NEXT A | {first.prediction.probability:.12e}"
            )

            print(
                f"P NEXT B | {second.prediction.probability:.12e}"
            )


# ================================================================
# ISPIS
# ================================================================

def print_header():

    print("=" * 66)

    print(
        "Quantum Dirac Delta V1"
    )

    print(
        "Discrete Impulses | Derivatives 0, 1, 2, 3"
    )

    print(
        "Qiskit 3 Qubits | Quantum Derivative Interference"
    )

    print(
        "Exact Inclusion Exclusion | Exact Global MAP"
    )

    print("=" * 66)


def print_result(result):

    print()

    print(
        result.path.name
    )

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.prediction.combination)}"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_identical_predictions(
        results
    )

    print()

    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Dirac Delta V1
Discrete Impulses | Derivatives 0, 1, 2, 3
Qiskit 3 Qubits | Quantum Derivative Interference
Exact Inclusion Exclusion | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54934816
TEST       | NLL 16.55139554
NEXT       | 12 16 18 20 26 31 37

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54888139
TEST       | NLL 16.54984505
NEXT       | 02 04 11 20 25 32 33

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54889101
TEST       | NLL 16.54831215
NEXT       | 03 06 08 12 19 24 38

==================================================================
"""



"""
Za NEXT diskretna adaptacija:
- δ — impuls svakog istorijskog pojavljivanja broja.
- δ′ — smer promene signala.
- δ″ — ubrzanje i promena zakrivljenosti.
- δ‴ — nagle promene dinamike.
- Quantum Interference — koherentno povezivanje amplituda različitih redova izvoda.
- NEXT — zajednička raspodela sedmorki sa egzaktnim globalnim MAP maksimumom.
Učenje relativnog doprinosa različitih redova diskretnih izvoda.

Za svaku sedmorku model računa verovatnoću da se među sedam kvantnih izlaza pojave sva četiri kanala. 
To povezuje brojeve unutar sedmorke. Ugrađene nezavisne provere formule i maksimuma na manjem primeru.


- Dirakovi impulsi istorijskih pojavljivanja.
- Diskretni izvodi prvog, drugog i trećeg reda.
- Qiskit sa 3 kubita, uključujući referentni kubit.
- Kvantna interferencija četiri reda izvoda.
- Zajednička raspodela preko principa uključenja i isključenja.
- Egzaktni globalni MAP svih 15.380.937 kombinacija.

Bez klasičnog ML regresora. 
Klasični deo priprema diskretne izvode, optimizuje parametre kvantnog kola i dekodira raspodelu.


Diskretni izvodi, Qiskit operator, kombinatorna normalizacija, hronološki indeksi, definicije funkcija i poziv print_result(result) unutar petlje za sva tri CSV-a.
"""
