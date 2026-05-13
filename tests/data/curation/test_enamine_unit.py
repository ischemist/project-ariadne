import os
import tempfile

import pytest

from directmultistep.data.curation.enamine import parse_enamine_line, process_enamine_file
from directmultistep.exceptions import FileFormatError

example_file = """
smiles	id	MW	HAC	sLogP	HBA	HBD	RotBonds	FSP3	TPSA	QED	lead-like	350/3_lead-like	fragments	strict_fragments	PPI_modulators	natural_product-like	Type	InChiKey
CCON=CC1=CC=CC=N1	s_4____158181____66689	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	CMUXGDPAWBITFJ-UHFFFAOYSA-N
CCON=CC1=CC=CN=C1	s_4____158181____66692	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	XEUVXWLTTPBQBS-UHFFFAOYSA-N
CCON=CC1=CC=CC=C1	s_4____158181____66702	149.193	11	2.057	2	0	3	0.222	21.590	0.476	True		True				S	YDDVBEKWFTVFQP-UHFFFAOYSA-N
CCON=C(C)C1=CC=CS1	s_4____158181____66785	169.249	11	2.509	3	0	3	0.375	21.590	0.503	True		True				S	UPGCCYZJLBFJIG-UHFFFAOYSA-N
CCON=CC1CC=CCC1	m_4____158181____66786	153.225	11	2.365	2	0	3	0.667	21.590	0.346	True		True			True	M	OHJBZRLRVQLOOK-UHFFFAOYSA-N
CCON=C(C)CCC(C)C	m_4____158181____66793	157.257	11	2.835	2	0	5	0.889	21.590	0.444	True						M	YUSKXLPQTIFKAJ-UHFFFAOYSA-N

"""


def test_parse_enamine_line():
    line = "CCON=CC1=CC=CC=N1	s_4____158181____66689	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	CMUXGDPAWBITFJ-UHFFFAOYSA-N"
    record = parse_enamine_line(line)
    assert record is not None
    assert record.smiles == "CCON=CC1=CC=CC=N1"
    assert record.bb_id1 == "158181"
    assert record.bb_id2 == "66689"
    assert record.type == "S"
    assert record.mol_id == "s_4____158181____66689"
    assert record.reac_id == "4"


def test_parse_enamine_line_different_id_lengths():
    # Test with first ID having 4 digits and second having 6 digits
    line = "CCON=CC1=CC=CC=N1	s_13____1234____666666	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	CMUXGDPAWBITFJ-UHFFFAOYSA-N"
    record = parse_enamine_line(line)
    assert record is not None
    assert record.smiles == "CCON=CC1=CC=CC=N1"
    assert record.bb_id1 == "1234"
    assert record.bb_id2 == "666666"
    assert record.type == "S"
    assert record.mol_id == "s_13____1234____666666"
    assert record.reac_id == "13"


def test_parse_enamine_line_mismatch():
    # Test warning for mismatch
    line = "CCON=CC1=CC=CC=N1	m_4____158181____66689	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	CMUXGDPAWBITFJ-UHFFFAOYSA-N"
    # This should log a warning but still parse
    record = parse_enamine_line(line)
    assert record is not None


def test_process_enamine_file():
    import bz2

    with tempfile.NamedTemporaryFile(mode="wb", suffix=".bz2", delete=False) as f:
        with bz2.BZ2File(f, "w") as bz2f:
            bz2f.write(
                b"smiles	id	MW	HAC	sLogP	HBA	HBD	RotBonds	FSP3	TPSA	QED	lead-like	350/3_lead-like	fragments	strict_fragments	PPI_modulators	natural_product-like	Type	InChiKey\n"
            )
            bz2f.write(
                b"CCON=CC1=CC=CC=N1	s_4____158181____66689	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	CMUXGDPAWBITFJ-UHFFFAOYSA-N\n"
            )
        temp_path = f.name

    records = list(process_enamine_file(temp_path))
    assert len(records) == 1
    assert records[0].smiles == "CCON=CC1=CC=CC=N1"

    os.unlink(temp_path)


def test_parse_enamine_line_wrong_columns():
    # Test with wrong number of columns
    line = "CCON=CC1=CC=CC=N1	s_4____158181____66689	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S"
    record = parse_enamine_line(line)
    assert record is None


def test_parse_enamine_line_invalid_id_format():
    # Test with id that has fewer than 3 parts after splitting
    line = "CCON=CC1=CC=CC=N1	s_4	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	CMUXGDPAWBITFJ-UHFFFAOYSA-N"
    record = parse_enamine_line(line)
    assert record is None


def test_process_enamine_file_non_bz2():
    # Test exception for non-bz2 file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".tsv", delete=False) as f:
        f.write("test")
        temp_path = f.name

    try:
        with pytest.raises(FileFormatError, match="Enamine file must be bz2 compressed") as exc_info:
            list(process_enamine_file(temp_path))
        assert exc_info.value.code == "io.compression_required"
        assert exc_info.value.context == {"path": temp_path, "required_suffix": ".bz2"}
    finally:
        os.unlink(temp_path)


def test_process_enamine_file_canonicalize():
    import bz2

    with tempfile.NamedTemporaryFile(mode="wb", suffix=".bz2", delete=False) as f:
        with bz2.BZ2File(f, "w") as bz2f:
            bz2f.write(
                b"smiles	id	MW	HAC	sLogP	HBA	HBD	RotBonds	FSP3	TPSA	QED	lead-like	350/3_lead-like	fragments	strict_fragments	PPI_modulators	natural_product-like	Type	InChiKey\n"
            )
            bz2f.write(
                b"CCON=CC1=CC=CC=N1	s_4____158181____66689	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	CMUXGDPAWBITFJ-UHFFFAOYSA-N\n"
            )
        temp_path = f.name

    records = list(process_enamine_file(temp_path, canonicalize=True))
    assert len(records) == 1
    # The SMILES is canonicalized to 'CCON=Cc1ccccn1'
    assert records[0].smiles == "CCON=Cc1ccccn1"

    os.unlink(temp_path)


def test_process_enamine_file_with_limit():
    import bz2

    with tempfile.NamedTemporaryFile(mode="wb", suffix=".bz2", delete=False) as f:
        with bz2.BZ2File(f, "w") as bz2f:
            bz2f.write(
                b"smiles	id	MW	HAC	sLogP	HBA	HBD	RotBonds	FSP3	TPSA	QED	lead-like	350/3_lead-like	fragments	strict_fragments	PPI_modulators	natural_product-like	Type	InChiKey\n"
            )
            bz2f.write(
                b"CCON=CC1=CC=CC=N1	s_4____158181____66689	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	CMUXGDPAWBITFJ-UHFFFAOYSA-N\n"
            )
            bz2f.write(
                b"CCON=CC1=CC=CN=C1	s_4____158181____66692	150.181	11	1.452	3	0	3	0.250	34.480	0.482	True		True	True			S	XEUVXWLTTPBQBS-UHFFFAOYSA-N\n"
            )
        temp_path = f.name

    # Test with limit=1 (header is skipped, so first data line)
    records = list(process_enamine_file(temp_path, limit=1))
    assert len(records) == 1
    assert records[0].smiles == "CCON=CC1=CC=CC=N1"  # Not canonicalized

    os.unlink(temp_path)
