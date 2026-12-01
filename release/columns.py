"""Column registry of the release: every column / dataset of every table and array is defined once, here and in the
export modules (``define``); ``data_dictionary.csv`` is written from the registry, and the writers refuse anything
without a definition."""
import h5py
import pandas as pd

COLUMNS = {}  # (table, column) -> dict(unit, definition, stage, letter)


def define(table, name, unit, definition, stage, letter=""):
    COLUMNS[(table, name)] = dict(table=table, column=name, unit=unit, definition=definition, stage=stage, letter_reference=letter)


def write_dictionary(out):
    df = pd.DataFrame(list(COLUMNS.values()))
    df.to_csv(out / "data_dictionary.csv", index=False)
    return df


def check_defined(table, df):
    undefined = [c for c in df.columns if (table, c) not in COLUMNS]
    assert not undefined, f"columns without a definition in {table}: {undefined}"


def write_h5(path, arrays, attrs, desc, table):
    with h5py.File(path, "w") as h:
        h.attrs.update(attrs)
        for k, v in arrays.items():
            assert (table, k) in COLUMNS, f"{table}/{k} has no definition"
            d = h.create_dataset(k, data=v, compression="gzip", compression_opts=4)
            d.attrs["description"] = COLUMNS[(table, k)]["definition"]
            d.attrs["units"] = COLUMNS[(table, k)]["unit"]


