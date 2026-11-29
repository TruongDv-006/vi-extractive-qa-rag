"""Danh sách từ chức năng cố định của dự án, không chọn từ tập val/test."""

# Giữ từ phủ định và từ hỏi để không bỏ tín hiệu quyết định đáp án.
DEFAULT_STOPWORDS = frozenset(
    {
        "và",
        "là",
        "của",
        "có",
        "cho",
        "các",
        "những",
        "một",
        "được",
        "với",
        "tại",
        "từ",
        "về",
        "để",
        "trong",
        "trên",
        "theo",
        "này",
        "đó",
        "khi",
    }
)
