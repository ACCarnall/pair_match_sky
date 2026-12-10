import numpy as np
import pandas as pd

from astropy.table import Table
from astropy.coordinates import SkyCoord, match_coordinates_sky
from astropy import units as u


JOIN_TYPES = ["1 and 2", "1 or 2", "All from 1", "All from 2",
              "1 not 2", "2 not 1"]
MATCH_SELECTIONS = ["Best match, symmetric", "All matches"]


def pair_match_sky(incat1, incat2, dist_arcsec, join_type="1 and 2",
                   match_selection="Best match, symmetric",
                   ra_col_1="ra", dec_col_1="dec",
                   ra_col_2="ra", dec_col_2="dec",
                   suffix1="_1", suffix2="_2"):

    """
    Cross-match two catalogues based on ra and dec within some tolerance.
    Reproduces as closely as possible TOPCAT's pair sky match algorithm.

    Output has the columns of incat1, then incat2 (columns present in
    both get suffix1/suffix2), then match_sep_arcsec. Rows without a
    counterpart have nulls in the other catalogue's columns. "1 not 2" and
    "2 not 1" return just that catalogue's unmatched rows and columns,
    unrenamed.
    """

    if join_type not in JOIN_TYPES:
        raise ValueError(f"join_type must be one of {JOIN_TYPES}, "
                         f"got {join_type!r}")

    kwargs = dict(join_type=join_type,
                  ra_col_1=ra_col_1, dec_col_1=dec_col_1,
                  ra_col_2=ra_col_2, dec_col_2=dec_col_2,
                  suffix1=suffix1, suffix2=suffix2)

    if match_selection == "Best match, symmetric":
        return pair_match_sky_symmetric(incat1, incat2, dist_arcsec, **kwargs)

    if match_selection == "All matches":
        return pair_match_sky_all(incat1, incat2, dist_arcsec, **kwargs)

    raise ValueError(f"match_selection must be one of {MATCH_SELECTIONS}, "
                     f"got {match_selection!r}")


def _skycoords(cat, ra_col, dec_col):
    return SkyCoord(ra=np.asarray(cat[ra_col], dtype=float)*u.degree,
                    dec=np.asarray(cat[dec_col], dtype=float)*u.degree)


def _nullable(df):
    """Use pandas nullable dtypes so that padding unmatched rows with nulls
    doesn't turn integer IDs into floats (which loses precision above 2**53)
    or booleans into objects."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_integer_dtype(df[col].dtype) and \
                not isinstance(df[col].dtype, pd.api.extensions.ExtensionDtype):
            df[col] = df[col].astype(str(df[col].dtype).capitalize())
        elif pd.api.types.is_bool_dtype(df[col].dtype):
            df[col] = df[col].astype("boolean")
    return df


def _assemble(cat1, cat2, idx1, idx2, sep_arcsec, join_type,
              suffix1, suffix2):
    """
    Build the output table from matched pairs.

    cat1, cat2 must have a default RangeIndex; idx1, idx2 are row positions
    of matched pairs and sep_arcsec their separations.
    """

    # As in TOPCAT, "1 not 2" and "2 not 1" return only the unmatched rows
    # of that catalogue, with its original columns and no separation column
    if join_type == "1 not 2":
        return cat1[~np.isin(np.arange(len(cat1)), idx1)].reset_index(drop=True)
    if join_type == "2 not 1":
        return cat2[~np.isin(np.arange(len(cat2)), idx2)].reset_index(drop=True)

    # Rename columns that are in both catalogues
    shared = cat1.columns.intersection(cat2.columns)
    cat1 = cat1.rename(columns={col: col+suffix1 for col in shared})
    cat2 = cat2.rename(columns={col: col+suffix2 for col in shared})

    pads_cat2 = join_type in ["1 or 2", "All from 1"]
    pads_cat1 = join_type in ["1 or 2", "All from 2"]
    if pads_cat1:
        cat1 = _nullable(cat1)
    if pads_cat2:
        cat2 = _nullable(cat2)

    matched = pd.concat([cat1.iloc[idx1].reset_index(drop=True),
                         cat2.iloc[idx2].reset_index(drop=True)], axis=1)
    matched["match_sep_arcsec"] = np.asarray(sep_arcsec, dtype=float)
    to_concat = [matched]

    if pads_cat2:
        # Rows from cat1 that are not in any matched pair
        to_concat.append(cat1[~np.isin(np.arange(len(cat1)), idx1)])

    if pads_cat1:
        # Rows from cat2 that are not in any matched pair
        to_concat.append(cat2[~np.isin(np.arange(len(cat2)), idx2)])

    # Template with every output column, so that all column orders/dtypes
    # are consistent even if some of the pieces are empty
    template = pd.concat([cat1.iloc[:0], cat2.iloc[:0]], axis=1)
    template["match_sep_arcsec"] = pd.Series(dtype=float)
    out = pd.concat([template] + to_concat, ignore_index=True)

    return out[template.columns].reset_index(drop=True)


def pair_match_sky_symmetric(incat1, incat2, dist_arcsec,
                             join_type="1 and 2",
                             ra_col_1="ra", dec_col_1="dec",
                             ra_col_2="ra", dec_col_2="dec",
                             suffix1="_1", suffix2="_2"):

    """
    Best match, symmetric: every row of either catalogue appears in at most
    one matched pair.

    As in TOPCAT, each row of the larger catalogue (catalogue 1 if they are
    the same size) is assigned its nearest neighbour in the other catalogue
    within dist_arcsec. Where several rows share the same nearest neighbour,
    only the closest pair is kept and the others are treated as unmatched.
    """

    cat1 = incat1.reset_index(drop=True)
    cat2 = incat2.reset_index(drop=True)

    idx1 = idx2 = np.array([], dtype=int)
    sep = np.array([], dtype=float)

    if len(cat1) > 0 and len(cat2) > 0:
        coords1 = _skycoords(cat1, ra_col_1, dec_col_1)
        coords2 = _skycoords(cat2, ra_col_2, dec_col_2)

        # Match from the larger catalogue into the smaller one
        from_1 = len(cat1) >= len(cat2)
        if from_1:
            nearest, sep_angle, _ = match_coordinates_sky(coords1, coords2)
        else:
            nearest, sep_angle, _ = match_coordinates_sky(coords2, coords1)

        sep_all = sep_angle.arcsec
        pairs = pd.DataFrame({"src": np.arange(len(nearest)),
                              "dst": nearest,
                              "sep": sep_all})
        pairs = pairs[pairs["sep"] <= dist_arcsec]

        # If several rows share the same nearest neighbour, keep the closest
        pairs = pairs.loc[pairs.groupby("dst")["sep"].idxmin()]

        src = pairs["src"].to_numpy(dtype=int)
        dst = pairs["dst"].to_numpy(dtype=int)
        sep = pairs["sep"].to_numpy(dtype=float)
        idx1, idx2 = (src, dst) if from_1 else (dst, src)

        # Order matched rows by their position in catalogue 1
        order = np.argsort(idx1, kind="stable")
        idx1, idx2, sep = idx1[order], idx2[order], sep[order]

    return _assemble(cat1, cat2, idx1, idx2, sep, join_type,
                     suffix1, suffix2)


def pair_match_sky_all(incat1, incat2, dist_arcsec, join_type="1 and 2",
                       ra_col_1="ra", dec_col_1="dec",
                       ra_col_2="ra", dec_col_2="dec",
                       suffix1="_1", suffix2="_2"):

    """All matches: every pair of rows within dist_arcsec is output."""

    cat1 = incat1.reset_index(drop=True)
    cat2 = incat2.reset_index(drop=True)

    idx1 = idx2 = np.array([], dtype=int)
    sep = np.array([], dtype=float)

    if len(cat1) > 0 and len(cat2) > 0:
        coords1 = _skycoords(cat1, ra_col_1, dec_col_1)
        coords2 = _skycoords(cat2, ra_col_2, dec_col_2)

        idx1, idx2, d2d, _ = coords2.search_around_sky(coords1,
                                                       dist_arcsec*u.arcsec)
        sep = d2d.arcsec

    return _assemble(cat1, cat2, idx1, idx2, sep, join_type,
                     suffix1, suffix2)


if __name__ == "__main__":
    # TESTING

    # COSMOS2025 photometric catalogue
    c2025_flux_path = "COSMOSWeb_mastercatalog_v1.1_photom_primary.fits"
    cosmos2025_fluxes = Table.read(c2025_flux_path)

    cosmos2025_fluxes = cosmos2025_fluxes[["id", "ra", "dec"]]
    cosmos2025_fluxes = cosmos2025_fluxes.to_pandas()

    # Khostovan et al. (2025) v1.1 specz compilation
    specz_path = "specz_compilation_COSMOS_DR1.1_unique.fits"
    khost = Table.read(specz_path).to_pandas()
    khost.rename(columns={"specz": "specz_khost", "ra_corrected": "ra",
                        "dec_corrected": "dec"}, inplace=True)

    khost = khost[["Id_specz", "ra", "dec"]]

    # DJA v4.5 NIRSpec catalogue
    dja_cat = pd.read_csv("dja_nirspec_v4.5.csv")

    out = pair_match_sky(khost, cosmos2025_fluxes, dist_arcsec=0.5,
                                ra_col_1="ra", dec_col_1="dec",
                                ra_col_2="ra", dec_col_2="dec",
                                suffix1="_khost", suffix2="_c2025",
                                join_type="All from 2",
                                match_selection="Best match, symmetric")

    print(out.shape)
    print(out.columns)
    print(out.columns.drop_duplicates())

    Table.from_pandas(out).write("test.fits", overwrite=True)
