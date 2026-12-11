/**
 * @file NamespaceHygieneTests.cpp
 * @brief Checks that nothing under spacetime/ is declared outside namespace Spacetime: every
 *        library source and header is scanned for top-level declarations. Allowed at the top
 *        level: `namespace Spacetime...` blocks, `namespace std` specializations, forward
 *        declarations of VTK classes, and VTK_MODULE_INIT(...).
 */

#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace
{
    /// `text` without comments, string and character literals, and preprocessor lines.
    std::string stripped(const std::string &text)
    {
        std::string out;
        out.reserve(text.size());
        bool line_start = true;
        for (size_t i = 0; i < text.size(); ++i)
        {
            const char c = text[i];
            if (line_start && c == '#')
            {
                // A preprocessor line, including its backslash continuations.
                while (i < text.size() && !(text[i] == '\n' && text[i - 1] != '\\'))
                    ++i;
                out += '\n';
                continue;
            }
            if (c == '/' && i + 1 < text.size() && text[i + 1] == '/')
            {
                while (i < text.size() && text[i] != '\n')
                    ++i;
                out += '\n';
                line_start = true;
                continue;
            }
            if (c == '/' && i + 1 < text.size() && text[i + 1] == '*')
            {
                i += 2;
                while (i + 1 < text.size() && !(text[i] == '*' && text[i + 1] == '/'))
                    ++i;
                ++i;
                out += ' ';
                continue;
            }
            if (c == 'R' && i + 2 < text.size() && text[i + 1] == '"')
            {
                // A raw string literal R"delim( ... )delim".
                const size_t open = text.find('(', i);
                const std::string end = ")" + text.substr(i + 2, open - i - 2) + "\"";
                i = text.find(end, open) + end.size() - 1;
                out += "\"\"";
                continue;
            }
            if (c == '"' || c == '\'')
            {
                for (++i; i < text.size() && text[i] != c; ++i)
                    if (text[i] == '\\')
                        ++i;
                out += "\"\"";
                continue;
            }
            out += c;
            if (c == '\n')
                line_start = true;
            else if (c != ' ' && c != '\t')
                line_start = false;
        }
        return out;
    }

    /// The top-level statements of `source` that are not allowed (see the file's description).
    std::vector<std::string> topLevelViolations(const std::string &source)
    {
        static const std::regex spacetime_namespace(R"(^\s*namespace\s+Spacetime(::\w+)*\s*$)");
        static const std::regex std_namespace(R"(^\s*namespace\s+std\s*$)");
        static const std::regex allowed_statement(R"(^\s*((class|struct)\s+vtk\w+|VTK_MODULE_INIT\s*\(\s*\w+\s*\))?\s*$)");

        const std::string text = stripped(source);
        std::vector<std::string> violations;
        int depth = 0; // brace depth inside an allowed top-level block
        std::string statement;
        for (const char c : text)
        {
            if (depth > 0)
            {
                depth += c == '{' ? 1 : c == '}' ? -1 : 0;
                continue;
            }
            if (c == '{')
            {
                if (!std::regex_match(statement, spacetime_namespace) && !std::regex_match(statement, std_namespace))
                    violations.push_back(statement);
                depth = 1;
                statement.clear();
            }
            else if (c == ';')
            {
                if (!std::regex_match(statement, allowed_statement))
                    violations.push_back(statement);
                statement.clear();
            }
            else
                statement += c == '\n' ? ' ' : c;
        }
        if (!std::regex_match(statement, allowed_statement))
            violations.push_back(statement);
        return violations;
    }
} // namespace

TEST(NamespaceHygiene, ScannerFlagsGlobalDeclarations)
{
    EXPECT_TRUE(topLevelViolations("namespace Spacetime::Types { int f(); }").empty());
    EXPECT_TRUE(topLevelViolations("#include <x>\n// a comment; {\nnamespace Spacetime\n{\n}\n").empty());
    EXPECT_TRUE(topLevelViolations("class vtkContext2D;\nnamespace std { template <> struct hash<int> {}; }").empty());
    EXPECT_EQ(topLevelViolations("int f();").size(), 1u);
    EXPECT_EQ(topLevelViolations("namespace { void g() {} }").size(), 1u);
    EXPECT_EQ(topLevelViolations("class KeyManager { };").size(), 1u);
    EXPECT_EQ(topLevelViolations("namespace detail { }").size(), 1u);
}

TEST(NamespaceHygiene, EverythingUnderSpacetimeIsInNamespaceSpacetime)
{
    const std::filesystem::path root = std::filesystem::path(PROJECT_SOURCE_DIR) / "spacetime";
    ASSERT_TRUE(std::filesystem::is_directory(root));
    size_t scanned = 0;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(root))
    {
        if (!entry.is_regular_file())
            continue;
        const std::string extension = entry.path().extension().string();
        if (extension != ".hpp" && extension != ".cpp" && extension != ".h" && !extension.empty())
            continue;
        std::ifstream file(entry.path());
        std::stringstream buffer;
        buffer << file.rdbuf();
        ++scanned;
        for (const std::string &violation : topLevelViolations(buffer.str()))
            ADD_FAILURE() << std::filesystem::relative(entry.path(), root).string() << ": top-level `" << violation
                          << "` is outside namespace Spacetime";
    }
    EXPECT_GT(scanned, 50u);
}
