from backbone_elasticity.data_access import reference_main


def test_reference_file_accepts_whitespace_in_state_count(tmp_path):
    source = tmp_path / "fb5.xml"
    source.write_text("<FB5-HMM><Size> 75 </Size><FB5_Emission/></FB5-HMM>")
    data = tmp_path / "data"
    reference_main([
        "--only", "fb5", "--fb5-file", str(source),
        "--cache-dir", str(tmp_path / "cache"), "--data-dir", str(data),
    ])
    assert (data / "journal.pcbi.0020131.sd001.txt").read_bytes() == source.read_bytes()
